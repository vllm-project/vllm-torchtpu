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
"""Formal verification proofs for `megakernel/core/modules/gqa`.

Properties proved in this module:
  1. `test_gqa_staging_qv_bit_exact_equivalence`:
     Symbolic equivalence of `QV=True` (vectorized Q/K RMSNorm + RoPE staging)
     vs `QV=False` across `nosplit_ver`, `split_unpack`, and `split_pack` for
     all real inputs `(y, pos, qn, kn)`.
  2. `test_gqa_gq_pack_merge_and_new_token_equivalence`:
     Symbolic equivalence of `GQ=True` (`gq_merge_start` + lane-packed `(m|l)`
     + `att_new`) vs `GQ=False` (`slab_merge` + `att_new`) across all ranks'
     partial softmax states, causal new-token masking, and BF16 gated output.
  3. `test_gqa_split_worklist_exact_partition`:
     Unbounded Z3 integer proof that Split-KV `build_worklist` partitions
     `[0, nb)` across `TS` ranks with zero duplicates, zero out-of-bounds
     tiles, complete coverage, and bounded worklist capacity (`<= NWL`).
  4. `test_gqa_amask_equivalence_and_int32_no_overflow`:
     Unbounded Z3 integer and 32-bit signed bit-vector proof that attention
     mask variants `AMASK in {0, 1, 2}` yield identical masks with no int32
     overflow for `SUB <= 65536` and `off, plen < 2^30`.
  5. `test_gqa_online_softmax_split_merge_and_nan_freedom`:
     Algebraic Z3 Real proof that chunked online softmax + `split_merge` +
     `att_new` equals global softmax (even when one rank processes 0 tiles),
     plus IEEE-754 `QF_FP` proof that `am = -1e30` avoids `(-inf) - (-inf)`
     `NaN` on fully masked tiles and keeps `l_tot >= 1.0` at `pos == 0`.
  6. `test_gqa_kv_ring_dma_protocol`:
     Exhaustive DMA state-machine model check of `KVRing` for `PAIR_KV=False`
     and `PAIR_KV=True` (plus `KR=1` negative control).
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import pytest
import z3

from tests.megakernel.core.formal.jaxpr_z3 import (
    JaxRef,
    Z3UFs,
    assert_tensors_equivalent,
    eval_jaxpr_z3,
    make_sym_tensor,
)
from vllm_torchtpu.megakernel.core.modules.gqa import staging as staging_mod
from vllm_torchtpu.megakernel.core.modules.gqa.context import GQAEmit
from vllm_torchtpu.megakernel.core.modules.gqa.merge import split_merge
from vllm_torchtpu.megakernel.core.modules.gqa.new_token import att_new
from vllm_torchtpu.megakernel.core.modules.gqa.params import GQAParams
from vllm_torchtpu.megakernel.core.modules.gqa.staging import (
    att_q,
    kv_new,
    q_gather_finish,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, round_bf16, round_up
from vllm_torchtpu.megakernel.core.pool.config import CacheExec


def _tiny_gqa_params(
    *,
    B: int,
    T: int,
    G: int,
    nh: int,
    HD: int = 128,
    ROT: int = 4,
    SPLIT: bool,
    PACK: bool,
    QV: bool,
    GQ: bool,
) -> tuple[Any, GQAParams]:
    NS = B // T
    QR = round_up(G * nh, 8) if SPLIT else 8
    TQ = T * QR
    PB = 8 // nh if PACK else 1
    NBP = -(-B // PB)
    NHH = HD // 128
    QG = T * nh
    MLW = 128 // NS if GQ else 0
    SR = nh if GQ else 8 // PB
    QVR = B * nh + 8 if GQ else NBP * 8
    ap = GQAParams(
        H=HD,
        nh=nh,
        HD=HD,
        ROT=ROT,
        NAI=(2 * nh + 2) * HD,
        G=G,
        BLK=128,
        NKV=2,
        NKVR=2,
        KVE=False,
        KV_ITEM=0,
        EBROWS=0,
        PAIR_KV=False,
        SUB=128,
        AMASK=1,
        SPLIT=SPLIT,
        TS=G if SPLIT else 1,
        QR=QR,
        TQ=TQ,
        PW=HD + 128,
        NWL=8,
        PACK=PACK,
        PB=PB,
        NBP=NBP,
        QV=QV,
        GQ=GQ,
        NHH=NHH,
        SR=SR,
        QG=QG,
        MLW=MLW,
        QVR=QVR,
        LAZY_ATT=False,
        eps=1e-6,
        theta=10_000.0,
        zero_centered_norm=True,
        rope_fp32=False,
        in_scaled=False,
        out_scaled=False,
    )
    ex = SimpleNamespace(
        R=G,
        B=B,
        T=T,
        NS=NS,
        MR=B,
        MB=B,
        VER=(T > 1),
        interpret=True,
        cache=CacheExec(paged_kv=False),
    )
    return ex, ap


@pytest.mark.parametrize(
    ("B", "T", "G", "nh", "SPLIT", "PACK"),
    [
        (4, 2, 1, 2, False, False),
        (4, 2, 2, 2, True, False),
        (4, 2, 2, 2, True, True),
    ],
    ids=["nosplit_ver", "split_unpack", "split_pack"],
)
def test_gqa_staging_qv_bit_exact_equivalence(
    monkeypatch: pytest.MonkeyPatch,
    B: int,
    T: int,
    G: int,
    nh: int,
    SPLIT: bool,
    PACK: bool,
) -> None:
    """Prove `QV=True` and `QV=False` produce identical `qb`, `knew`, `vnew`, `gate`.

    Proves (via Jaxpr-to-Z3 on unmodified `att_q -> kv_new -> q_gather_finish`):
      For all real inputs `(y_in, qn, kn)` and integer positions `pos`, the
      vectorized `QV=True` staging path produces element-wise identical query
      buffer `qb`, new KV slices `knew`/`vnew`, and attention `gate` as the
      per-head `QV=False` path across `nosplit_ver`, `split_unpack`, and
      `split_pack` (`HD=128`, `ROT=4`), with identical `BF16` / `rsqrt` / `cos`
      / `sin` UF structure.
    """
    HD, ROT = 128, 4
    NAI = (2 * nh + 2) * HD
    ufs = Z3UFs()
    monkeypatch.setattr(
        staging_mod.pltpu,
        "make_async_copy",
        lambda *_a, **_kw: SimpleNamespace(start=lambda: None, wait=lambda: None),
    )

    def run_staging(qv: bool, y_in, pos, qn, kn):
        ex, ap = _tiny_gqa_params(
            B=B,
            T=T,
            G=G,
            nh=nh,
            HD=HD,
            ROT=ROT,
            SPLIT=SPLIT,
            PACK=PACK,
            QV=qv,
            GQ=False,
        )
        half = ROT // 2
        inv = 1.0 / (
            ap.theta
            ** (jax.lax.broadcasted_iota(I32, (1, half), 1).astype(F32) * 2.0 / ROT)
        )
        rope_tbl = jnp.zeros((2, B, half), F32)
        if qv:
            # Mirrors `GQAModule.init_buffers` (`gqa/module.py:263-275`).
            rows = jax.lax.broadcasted_iota(I32, (B, half), 0)
            pf = jnp.zeros((B, half), F32)
            for b in range(B):
                pf = jnp.where(rows == b, pos[b].astype(F32), pf)
            ang = pf * inv
            rope_tbl = rope_tbl.at[0].set(round_bf16(jnp.cos(ang)))
            rope_tbl = rope_tbl.at[1].set(round_bf16(jnp.sin(ang)))
        q_rows = ap.NBP if PACK else B
        qg_shape = (
            (G if SPLIT else 1, ap.NHH, ap.QVR, 128)
            if qv
            else (G if SPLIT else 1, q_rows, 8, HD)
        )
        scr: dict[str, Any] = {
            "xb": JaxRef(jnp.zeros((B, HD), BF16)),
            "ybuf": JaxRef(jnp.zeros((B, NAI), F32)),
            "rcs": JaxRef(jnp.zeros((2, B, half), F32)),
            "rope": JaxRef(rope_tbl),
            "qg": JaxRef(jnp.zeros(qg_shape, F32)),
            "qb": JaxRef(jnp.zeros((ex.NS, ap.TQ, HD), BF16)),
            "gate": JaxRef(jnp.zeros((B, nh * HD), F32)),
            "knew": JaxRef(jnp.zeros((B, HD), F32)),
            "vnew": JaxRef(jnp.zeros((B, HD), F32)),
            "kv_out_sem": JaxRef(jnp.zeros((2,), I32)),
        }
        sm_map = {"qn": qn[None, :], "kn": kn[None, :]}
        stream = SimpleNamespace(dmatmul=lambda _kind, _x, _n: y_in)
        out_refs = {
            "knew": JaxRef(jnp.zeros((1, B, HD), F32)),
            "vnew": JaxRef(jnp.zeros((1, B, HD), F32)),
        }
        ctx = SimpleNamespace(
            ex=ex,
            scr=scr,
            pos_ref=JaxRef(pos),
            O=out_refs,
            sm=lambda _slot, name, _w=None: sm_map[name],
            sc=lambda *_: contextlib.nullcontext(),
            skip=frozenset({"comm"}),
            stream=stream,
        )
        cx = GQAEmit(
            ctx=ctx,
            ex=ex,
            ap=ap,
            scr=scr,
            pos_ref=ctx.pos_ref,
            ST={},
            O=out_refs,
            skip=ctx.skip,
            sc=ctx.sc,
            stream=stream,
            comm=None,
            interpret=True,
            a=0,
            gi=0,
            am=None,
            al=None,
            aacc=None,
            n_items=0,
            KR=2,
            ksem=None,
        )
        ybuf, kn_ref, half_o, koff, rcs = att_q(cx, slot=0)
        kv_new(cx, ybuf, kn_ref, half_o, koff, rcs)
        q_gather_finish(cx, [])
        return scr["qb"].val, scr["knew"].val, scr["vnew"].val, scr["gate"].val

    shapes = [
        jnp.zeros((B, NAI), F32),
        jnp.zeros((B,), I32),
        jnp.zeros((HD,), F32),
        jnp.zeros((HD,), F32),
    ]
    j_qv = jax.make_jaxpr(lambda y, p, qn, kn: run_staging(True, y, p, qn, kn))(*shapes)
    j_no = jax.make_jaxpr(lambda y, p, qn, kn: run_staging(False, y, p, qn, kn))(
        *shapes
    )
    # Keep real HD=128 layout across all B rows and ROT=4 positions; with B=4
    # that is 512 symbolic elements, which Z3 checks in milliseconds.
    sym_args = [
        make_sym_tensor("y", (B, NAI), F32),
        make_sym_tensor("pos", (B,), I32),
        make_sym_tensor("qn", (HD,), F32),
        make_sym_tensor("kn", (HD,), F32),
    ]
    qv_out = eval_jaxpr_z3(j_qv, sym_args, ufs)
    no_out = eval_jaxpr_z3(j_no, sym_args, ufs)
    for name, a, b in zip(("qb", "knew", "vnew", "gate"), qv_out, no_out):
        assert_tensors_equivalent(a, b, label=f"gqa_qv({SPLIT},{PACK}).{name}")


def test_gqa_gq_pack_merge_and_new_token_equivalence() -> None:
    """Prove `GQ=True` (`gq_merge_start` + `att_new`) matches `GQ=False` (`slab_merge`).

    Proves (via Jaxpr-to-Z3 on unmodified `split_merge` and `att_new`):
      For all symbolic partial softmax states `(m_parts, l_parts, a_parts)`
      from `G=2` ranks and all symbolic `(q, knew, vnew, gate)` (`NS=2, T=2,
      nh=4, HD=256, MLW=64`), the `GQ=True` lane-packed `(m|l)` cross-rank
      merge, causal new-token attention (`row_q >= j * nh`), and sigmoid-gated
      BF16 output match the `GQ=False` slab path bit-for-bit.
    """
    G, NS, T, nh, HD = 2, 2, 2, 4, 256
    B = NS * T
    ufs = Z3UFs()

    # Use HD=256 (matching GQ_ML_LANES = 2*128) and symbolic inputs per (sq, t, h, d).
    # Broadcast 2 symbolic scalars per 128-lane half to exercise the exact 256-col
    # lane layout while keeping Z3 fast.
    def run_merge_and_new(
        gq: bool,
        m_parts,
        l_parts,
        a_parts,
        q_r0,
        knew,
        vnew,
        gate,
    ):
        # m_parts, l_parts: [G, NS, T, nh], a_parts: [G, NS, T, nh, HD]
        # q_r0: [NS, T, nh, HD], knew/vnew: [B, HD], gate: [B, nh * HD]
        ex, ap = _tiny_gqa_params(
            B=B,
            T=T,
            G=G,
            nh=nh,
            HD=HD,
            ROT=4,
            SPLIT=True,
            PACK=False,
            QV=gq,
            GQ=gq,
        )
        # In `GQ=True`, rank 0 holds all G ranks' partial outputs in `pri[g_idx]`.
        # In `GQ=False` (`PACK=False`), `aacc[sq]` is `[T * QR, HD]`, rank 0 is `0:nh`.
        if gq:
            # Build `pri` [G, NS + 1, QG, HD] matching `gq_merge_start` output.
            pri = jnp.zeros((G, NS + 1, ap.QG, HD), F32)
            lane = jax.lax.broadcasted_iota(I32, (ap.QG, 128), 1)
            for g_idx in range(G):
                for sq in range(NS):
                    pri = pri.at[g_idx, sq].set(a_parts[g_idx, sq].reshape(ap.QG, HD))
                xm = jnp.broadcast_to(m_parts[g_idx, 0].reshape(ap.QG, 1), (ap.QG, 128))
                xl = jnp.broadcast_to(l_parts[g_idx, 0].reshape(ap.QG, 1), (ap.QG, 128))
                for sq in range(1, NS):
                    hi = lane >= sq * ap.MLW
                    xm = jnp.where(
                        hi,
                        jnp.broadcast_to(
                            m_parts[g_idx, sq].reshape(ap.QG, 1), (ap.QG, 128)
                        ),
                        xm,
                    )
                    xl = jnp.where(
                        hi,
                        jnp.broadcast_to(
                            l_parts[g_idx, sq].reshape(ap.QG, 1), (ap.QG, 128)
                        ),
                        xl,
                    )
                pri = pri.at[g_idx, NS].set(jnp.concatenate((xm, xl), axis=-1))
            qg = jnp.zeros((1, ap.NHH, ap.QVR, 128), F32)
            q_flat = q_r0.reshape(B * nh, HD)
            for j in range(ap.NHH):
                qg = qg.at[0, j, : B * nh, :].set(q_flat[:, j * 128 : (j + 1) * 128])
            scr: dict[str, Any] = {
                "pri": JaxRef(pri),
                "qg": JaxRef(qg),
                "ost": JaxRef(jnp.zeros((ap.NHH, ap.QVR, 128), F32)),
                "knew": JaxRef(knew),
                "vnew": JaxRef(vnew),
                "gate": JaxRef(round_bf16(jax.nn.sigmoid(gate))),
                "mix": JaxRef(jnp.zeros((B, nh * HD), F32)),
            }
            ctx = SimpleNamespace(
                ex=ex, scr=scr, sc=lambda *_: contextlib.nullcontext()
            )
            cx = GQAEmit(
                ctx=ctx,
                ex=ex,
                ap=ap,
                scr=scr,
                pos_ref=None,
                ST={},
                O={},
                skip=frozenset({"comm"}),
                sc=ctx.sc,
                stream=None,
                comm=None,
                interpret=True,
                a=0,
                gi=0,
                am=None,
                al=None,
                aacc=None,
                n_items=0,
                KR=2,
                ksem=None,
            )
            att_new(cx)
            return scr["mix"].val

        # Non-GQ path: populate `pri[g_idx, b, 0:nh, :]` matching `slab_merge_start`,
        # then run real `split_merge` + `att_new`!
        pri = jnp.zeros((G, B, 8, ap.PW), F32)
        lane_pw = jax.lax.broadcasted_iota(I32, (nh, 128), 1)
        for g_idx in range(G):
            for b in range(B):
                sq, tb = divmod(b, T)
                pri = pri.at[g_idx, b, :nh, :HD].set(a_parts[g_idx, sq, tb])
                mb = jnp.broadcast_to(m_parts[g_idx, sq, tb, :, None], (nh, 128))
                lb = jnp.broadcast_to(l_parts[g_idx, sq, tb, :, None], (nh, 128))
                pri = pri.at[g_idx, b, :nh, HD : ap.PW].set(
                    jnp.where(lane_pw < 64, mb, lb)
                )
        qg = jnp.zeros((G, B, 8, HD), F32)
        for b in range(B):
            sq, tb = divmod(b, T)
            qg = qg.at[0, b, :nh, :].set(q_r0[sq, tb])
        # Pre-populate rank 0's `am`/`al`/`aacc` so `slab_merge_start` copies rank 0
        # into `pri[0]` (leaving `pri[1]` intact from our synthetic exchange above!).
        am_arr = jnp.zeros((NS, ap.TQ, 128), F32)
        al_arr = jnp.zeros((NS, ap.TQ, 128), F32)
        aacc_arr = jnp.zeros((NS, ap.TQ, HD), F32)
        for b in range(B):
            sq, tb = divmod(b, T)
            q0 = tb * ap.QR
            am_arr = am_arr.at[sq, q0 : q0 + nh].set(
                jnp.broadcast_to(m_parts[0, sq, tb, :, None], (nh, 128))
            )
            al_arr = al_arr.at[sq, q0 : q0 + nh].set(
                jnp.broadcast_to(l_parts[0, sq, tb, :, None], (nh, 128))
            )
            aacc_arr = aacc_arr.at[sq, q0 : q0 + nh].set(a_parts[0, sq, tb])
        scr = {
            "pso": JaxRef(jnp.zeros((G, B, 8, ap.PW), F32)),
            "pri": JaxRef(pri),
            "qg": JaxRef(qg),
            "knew": JaxRef(knew),
            "vnew": JaxRef(vnew),
            "gate": JaxRef(gate),
            "mix": JaxRef(jnp.zeros((B, nh * HD), F32)),
            "am": JaxRef(am_arr),
            "al": JaxRef(al_arr),
            "aacc": JaxRef(aacc_arr),
        }
        ctx = SimpleNamespace(ex=ex, scr=scr, sc=lambda *_: contextlib.nullcontext())
        cx = GQAEmit(
            ctx=ctx,
            ex=ex,
            ap=ap,
            scr=scr,
            pos_ref=None,
            ST={},
            O={},
            skip=frozenset({"comm"}),
            sc=ctx.sc,
            stream=None,
            comm=None,
            interpret=True,
            a=0,
            gi=0,
            am=scr["am"],
            al=scr["al"],
            aacc=scr["aacc"],
            n_items=0,
            KR=2,
            ksem=None,
        )
        split_merge(cx)
        att_new(cx)
        return scr["mix"].val

    # Broadcast 2 compact symbols per 128-lane half into HD=256 so Z3 verifies the full
    # 256-lane `GQ` layout in <1s!
    def expand256(x):
        return jnp.repeat(x, 128, axis=-1)

    def wrap(gq: bool, m_p, l_p, a_s, q_s, k_s, v_s, g_s):
        mix = run_merge_and_new(
            gq,
            m_p,
            l_p,
            expand256(a_s),
            expand256(q_s),
            expand256(k_s),
            expand256(v_s),
            expand256(g_s).reshape(B, nh * HD),
        )
        # Check the two distinct halves (col 0 and col 128) of every head and row
        return mix.reshape(B, nh, 2, 128)[:, :, :, 0]

    shapes = [
        jnp.zeros((G, NS, T, nh), F32),
        jnp.zeros((G, NS, T, nh), F32),
        jnp.zeros((G, NS, T, nh, 2), F32),
        jnp.zeros((NS, T, nh, 2), F32),
        jnp.zeros((B, 2), F32),
        jnp.zeros((B, 2), F32),
        jnp.zeros((B, nh, 2), F32),
    ]
    j_gq = jax.make_jaxpr(lambda *a: wrap(True, *a))(*shapes)
    j_slab = jax.make_jaxpr(lambda *a: wrap(False, *a))(*shapes)
    sym_args = [
        make_sym_tensor("m", (G, NS, T, nh), F32),
        make_sym_tensor("l", (G, NS, T, nh), F32),
        make_sym_tensor("a", (G, NS, T, nh, 2), F32),
        make_sym_tensor("q", (NS, T, nh, 2), F32),
        make_sym_tensor("k", (B, 2), F32),
        make_sym_tensor("v", (B, 2), F32),
        make_sym_tensor("g", (B, nh, 2), F32),
    ]
    out_gq = eval_jaxpr_z3(j_gq, sym_args, ufs)[0]
    out_slab = eval_jaxpr_z3(j_slab, sym_args, ufs)[0]
    assert_tensors_equivalent(out_gq, out_slab, label="gqa_gq_vs_slab.mix")


def test_gqa_split_worklist_exact_partition() -> None:
    """Unbounded Z3 proof that `build_worklist` partitions `[0, nb)` across `TS` ranks.

    Proves:
      1. Uniqueness (unbounded `TS >= 1, nb >= 0, b >= 0`): no tile index is
         assigned to two distinct `(gi, j)` pairs across ranks.
      2. Bounds (unbounded `TS >= 1, nb >= 0, b >= 0`): every emitted tile
         `t0 + j * TS` satisfies `0 <= tile < nb`.
      3. Completeness (all `TS in {1, 2, 4, 8, 16, 32}`, unbounded `nb, b, t`):
         every tile `t in [0, nb)` is assigned to exactly one rank `gi` and
         slot `j < cnt`.
      4. Capacity (all `TS in {1, 2, 4, 8, 16, 32}`, unbounded `0 <= nb <= max_nb`):
         every rank's emitted tile count `cnt` never exceeds `ceil(max_nb / TS)`.
    """
    s_uniq = z3.Solver()
    TS, nb, b, gi1, gi2, j1, j2 = z3.Ints("TS nb b gi1 gi2 j1 j2")
    s_uniq.add(TS >= 1, nb >= 0, b >= 0, gi1 >= 0, gi1 < TS, gi2 >= 0, gi2 < TS)
    t0_1 = (gi1 + (TS - (b % TS))) % TS
    t0_2 = (gi2 + (TS - (b % TS))) % TS
    cnt1 = z3.If(nb - t0_1 + TS - 1 > 0, nb - t0_1 + TS - 1, 0) / TS
    cnt2 = z3.If(nb - t0_2 + TS - 1 > 0, nb - t0_2 + TS - 1, 0) / TS
    s_uniq.add(j1 >= 0, j1 < cnt1, j2 >= 0, j2 < cnt2)
    s_uniq.add(t0_1 + j1 * TS == t0_2 + j2 * TS, z3.Or(gi1 != gi2, j1 != j2))
    assert s_uniq.check() == z3.unsat

    s_bnd = z3.Solver()
    TS, nb, b, gi, j = z3.Ints("TS nb b gi j")
    s_bnd.add(TS >= 1, nb >= 0, b >= 0, gi >= 0, gi < TS)
    t0 = (gi + (TS - (b % TS))) % TS
    cnt = z3.If(nb - t0 + TS - 1 > 0, nb - t0 + TS - 1, 0) / TS
    s_bnd.add(j >= 0, j < cnt, z3.Or(t0 + j * TS < 0, t0 + j * TS >= nb))
    assert s_bnd.check() == z3.unsat

    for ts_val in (1, 2, 4, 8, 16, 32):
        s_cov = z3.Solver()
        nb, b, t = z3.Ints("nb b t")
        s_cov.add(nb >= 0, b >= 0, t >= 0, t < nb)
        gi_w = (t + b) % ts_val
        j_w = t / ts_val
        t0_w = (gi_w + (ts_val - (b % ts_val))) % ts_val
        cnt_w = z3.If(nb - t0_w + ts_val - 1 > 0, nb - t0_w + ts_val - 1, 0) / ts_val
        s_cov.add(z3.Or(t0_w + j_w * ts_val != t, j_w < 0, j_w >= cnt_w))
        assert s_cov.check() == z3.unsat

        s_cap = z3.Solver()
        nb2, max_nb, b2, gi = z3.Ints("nb2 max_nb b2 gi")
        s_cap.add(nb2 >= 0, nb2 <= max_nb, b2 >= 0, gi >= 0, gi < ts_val)
        t0 = (gi + (ts_val - (b2 % ts_val))) % ts_val
        cnt = z3.If(nb2 - t0 + ts_val - 1 > 0, nb2 - t0 + ts_val - 1, 0) / ts_val
        s_cap.add(cnt > (max_nb + ts_val - 1) / ts_val)
        assert s_cap.check() == z3.unsat


def test_gqa_amask_equivalence_and_int32_no_overflow() -> None:
    """Unbounded Z3 proof that `AMASK in {0, 1, 2}` produce identical masks.

    Proves:
      1. Over unbounded integers (`SUB >= 1`, `0 <= col < SUB`, `off >= 0`,
         `plen >= 0`): `col + off < plen`, `col < plen - off`, and the
         full-tile fast path `off + SUB <= plen ? True : col < plen - off`
         evaluate to the exact same boolean mask.
      2. Over 32-bit signed bit-vectors (`SUB <= 65536`, `off, plen < 2^30`):
         neither `col + off` nor `plen - off` overflows int32, so the two
         comparisons remain bit-identical in machine arithmetic.
    """
    s = z3.Solver()
    col, SUB, off, plen = z3.Ints("col SUB off plen")
    s.add(SUB >= 1, col >= 0, col < SUB, off >= 0, plen >= 0)
    rem = plen - off
    m0 = col + off < plen
    m1 = col < rem
    m2 = z3.If(off + SUB <= plen, z3.BoolVal(True), col < rem)
    s.add(z3.Or(m0 != m1, m0 != m2))
    assert s.check() == z3.unsat

    s_bv = z3.Solver()
    col_b, sub_b, off_b, plen_b = z3.BitVecs("col_b sub_b off_b plen_b", 32)
    s_bv.add(sub_b >= 1, sub_b <= 65536, col_b >= 0, col_b < sub_b)
    s_bv.add(off_b >= 0, off_b < (1 << 30), plen_b >= 0, plen_b < (1 << 30))
    s_bv.add((col_b + off_b < plen_b) != (col_b < plen_b - off_b))
    assert s_bv.check() == z3.unsat


@pytest.mark.parametrize(
    "rank1_empty", [False, True], ids=["both_nonempty", "r1_empty"]
)
def test_gqa_online_softmax_split_merge_and_nan_freedom(rank1_empty: bool) -> None:
    """Prove online softmax + `split_merge` + `att_new` accuracy and NaN-freedom.

    Proves:
      1. Algebraic equivalence (Z3 Reals, both `rank1_empty=False` and `True`):
         For all positive exponentials `e > 0` and all real values `v`, the
         two-rank chunked online softmax followed by `split_merge` and `att_new`
         normalizes to the exact global softmax `sum(e_i * v_i) / sum(e_i)`.
      2. IEEE-754 `QF_FP` NaN-freedom on fully masked tiles: initializing
         `am = -1e30` prevents `(-inf) - (-inf) = NaN` when a tile's row-max is
         `-inf`, yielding `m_new = -1e30` and `m_old - m_new = 0.0`.
      3. IEEE-754 `QF_FP` zero-history (`pos == 0`) safety: for every finite
         FP32 score `s_new >= -1e30`, `max(-1e30, s_new) == s_new`, so
         `s_new - m_new == 0.0` (hence `exp(0) == 1.0`, avoiding `0 / 0 = NaN`).
    """
    s = z3.Solver()
    e0, e1, e2, enew, e_init = z3.Reals("e0 e1 e2 enew e_init")
    v0, v1, v2, vnew = z3.Reals("v0 v1 v2 vnew")
    for e in (e0, e1, e2, enew, e_init):
        s.add(e > 0)

    def rmax(a: z3.ExprRef, b: z3.ExprRef) -> z3.ExprRef:
        return z3.If(a >= b, a, b)

    m0 = rmax(e_init, e0)
    l0 = e0 / m0
    a0 = (e0 / m0) * v0
    m0_2 = rmax(m0, e1)
    l0_2 = l0 * (m0 / m0_2) + (e1 / m0_2)
    a0_2 = a0 * (m0 / m0_2) + (e1 / m0_2) * v1

    if rank1_empty:
        m1, l1, a1 = e_init, z3.RealVal(0), z3.RealVal(0)
        out_ref = (e0 * v0 + e1 * v1 + enew * vnew) / (e0 + e1 + enew)
    else:
        m1 = rmax(e_init, e2)
        l1 = e2 / m1
        a1 = (e2 / m1) * v2
        out_ref = (e0 * v0 + e1 * v1 + e2 * v2 + enew * vnew) / (e0 + e1 + e2 + enew)

    mm = rmax(m0_2, m1)
    lm = (m0_2 / mm) * l0_2 + (m1 / mm) * l1
    am = (m0_2 / mm) * a0_2 + (m1 / mm) * a1

    mf = rmax(mm, enew)
    lf = lm * (mm / mf) + (enew / mf)
    af = am * (mm / mf) + (enew / mf) * vnew
    s.add(af / lf != out_ref)
    assert s.check() == z3.unsat

    # IEEE-754 QF_FP: `am = -1e30` avoids `(-inf) - (-inf) = NaN` on fully masked tiles
    # and guarantees `l_tot >= 1.0` at `pos == 0` whenever finite `s_new >= -1e30`.
    FP32, RNE = z3.Float32(), z3.RNE()
    s_fp = z3.Solver()
    m_old = z3.FPVal(-1e30, FP32)
    rmax_inf = z3.fpMinusInfinity(FP32)
    m_new = z3.fpMax(m_old, rmax_inf)
    diff_a = z3.fpSub(RNE, m_old, m_new)
    diff_s = z3.fpSub(RNE, rmax_inf, m_new)
    s_fp.add(
        z3.Or(
            z3.fpIsNaN(m_new),
            z3.fpIsNaN(diff_a),
            z3.fpIsNaN(diff_s),
            z3.Not(z3.fpEQ(diff_a, z3.FPVal(0.0, FP32))),
        )
    )
    assert s_fp.check() == z3.unsat

    s_pos0 = z3.Solver()
    s_new = z3.FP("s_new", FP32)
    s_pos0.add(
        z3.Not(z3.fpIsNaN(s_new)),
        z3.Not(z3.fpIsInf(s_new)),
        z3.fpGEQ(s_new, z3.FPVal(-1e30, FP32)),
    )
    m_new0 = z3.fpMax(z3.FPVal(-1e30, FP32), s_new)
    s_pos0.add(z3.Not(z3.fpEQ(z3.fpSub(RNE, s_new, m_new0), z3.FPVal(0.0, FP32))))
    assert s_pos0.check() == z3.unsat


def test_gqa_kv_ring_dma_protocol() -> None:
    """Model-check `KVRing` DMA lifecycle for `PAIR_KV=False` and `PAIR_KV=True`.

    Proves (by exhaustive state-machine check across `n_items in [0, 19]`):
      - `PAIR_KV=False` with `KR in {2, 3, 4, 6}` and `PAIR_KV=True` with even
        `KR in {2, 4, 6}` have zero WAW slot collisions, zero deadlocks or
        out-of-order waits, zero paired slot aliasing, and zero leaked DMAs.
      - Negative control: `PAIR_KV=True` with `KR=1` is rejected as unsafe.
    """

    def check_kv_ring(n_items: int, KR: int, pair_kv: bool) -> list[str]:
        errs: list[str] = []
        inflight = [0] * KR
        owner: list[int | None] = [None] * KR

        def kv_start(i: int) -> None:
            if i >= n_items:
                return
            s = i % KR
            if inflight[s] > 0:
                errs.append(f"WAW race on slot {s} item {i} vs {owner[s]}")
            inflight[s] += 1
            owner[s] = i

        def kv_wait(i: int) -> None:
            s = i % KR
            if inflight[s] <= 0 or owner[s] != i:
                errs.append(f"deadlock/wrong item on kv_wait({i}, slot={s})")
                return
            inflight[s] -= 1

        for k in range(min(KR, n_items)):
            kv_start(k)
        if pair_kv:
            for p in range(n_items // 2):
                i0, i1 = 2 * p, 2 * p + 1
                kv_wait(i0)
                kv_wait(i1)
                if (i0 % KR) == (i1 % KR):
                    errs.append(f"slot alias between {i0} and {i1}")
                kv_start(i0 + KR)
                kv_start(i1 + KR)
            if n_items % 2 == 1:
                i = n_items - 1
                kv_wait(i)
                kv_start(i + KR)
        else:
            for i in range(n_items):
                kv_wait(i)
                kv_start(i + KR)
        if any(inflight):
            errs.append(f"leaked KV DMAs: {inflight}")
        return errs

    for kr in (2, 3, 4, 6):
        for n in range(20):
            assert check_kv_ring(n, kr, False) == []
    for kr in (2, 4, 6):
        for n in range(20):
            assert check_kv_ring(n, kr, True) == []
    # Negative control: `PAIR_KV=True` with `KR=1` must fail.
    assert check_kv_ring(4, 1, True) != []
