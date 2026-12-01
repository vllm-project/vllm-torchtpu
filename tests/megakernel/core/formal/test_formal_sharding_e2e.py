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
"""End-to-end multi-rank sharding equivalence proofs for `megakernel/core`.

Unlike single-rank kernel proofs that assume pre-sharded inputs, each test in
this module proves the complete multi-rank composition theorem:
    merge_ranks(rank_r(shard(W, r), X) for r in 0..R-1) == single_rank(W, X)
over all real-valued inputs `(X, W, ...)` via `Jaxpr-to-Z3` and multi-rank
symbolic execution.

Properties proved in this module:
  1. `test_e2e_tp_swiglu_mlp_with_allreduce_matches_single_rank`:
     TP (`R in {2, 4}`, flat `HIER=0`, `RSAG`, and `HIER=3`, with and without
     intermediate BF16 rounding): sharding global `(W_gate, W_up, W_down)` via
     production `slice_alias_targets`, executing per-rank SwiGLU (`silu_mul`) +
     row-parallel matmul, and reducing via production `AllReduceRing` across
     `R` concurrent ranks equals single-rank (`R=1`) global MLP on every rank.
  2. `test_e2e_tp_gdn_layer_matches_single_rank`:
     GDN TP (`R=2`, decode `T=1` and verify `T=2`): sharding global GDN weights
     via production `slice_alias_targets` (`channel_splits` for `QKV` and
     `shard_axis` for `Z` / `W_out`), executing production `conv_step` and
     `gdn_rec` independently on each rank, and summing row-parallel output
     projections equals single-rank (`R=1`) full-head GDN for both hidden
     output and re-interleaved recurrent / conv states.
  3. `test_e2e_ep_eplb_moe_layer_matches_single_rank`:
     MoE EP + EPLB (`R=2, ER=2, EXTRA=1, E=4, B=2, TOPK=2`): placing primary
     and redundant experts via production `default_eplb_cores`, encoding
     `ecopy` via production `encode_eplb_ecopy`, dispatching hits across ranks
     via Po2C (including replica offloading onto rank 1's replica slot),
     executing production `moe/experts.py:expert` on each rank's physical
     weight slots, and summing partials equals single-rank global `moe_reference`.
  4. `test_e2e_gqa_split_kv_and_kv_repeat_matches_single_rank`:
     GQA Split-KV + `kv_repeat` (`G=2`, `NKV=2`, `R=4`, both balanced `nb=3`
     and empty-rank `nb=1`, `GQ in {False, True}`): sharding `W_k`/`W_v` via
     production `slice_alias_targets(..., kv_repeat=True)`, partitioning KV
     pages across `G=2` ranks via `build_worklist`, executing per-rank online
     softmax followed by production `split_merge` + `att_new` equals
     single-rank global attention over all KV pages + new token.
"""

from __future__ import annotations

import contextlib
import threading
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
from tests.megakernel.core.formal.test_formal_collectives import (
    _alloc_rank_scratch,
    _MultiRankFabric,
    _SymArray,
    _SymJnp,
    _tiny_cp,
)
from tests.megakernel.core.formal.test_formal_gqa import _tiny_gqa_params
from vllm_torchtpu.megakernel.core.collectives import ring as ring_mod
from vllm_torchtpu.megakernel.core.collectives.ring import AllReduceRing
from vllm_torchtpu.megakernel.core.decls import HFParamDecl, ParamTransform, VLLMAlias
from vllm_torchtpu.megakernel.core.modules.gdn.conv import conv_step
from vllm_torchtpu.megakernel.core.modules.gdn.params import GDNParams
from vllm_torchtpu.megakernel.core.modules.gdn.recurrence import gdn_rec
from vllm_torchtpu.megakernel.core.modules.gqa.context import GQAEmit
from vllm_torchtpu.megakernel.core.modules.gqa.merge import split_merge
from vllm_torchtpu.megakernel.core.modules.gqa.new_token import att_new
from vllm_torchtpu.megakernel.core.modules.moe import experts as exp_mod
from vllm_torchtpu.megakernel.core.modules.moe.context import MoEEmit
from vllm_torchtpu.megakernel.core.modules.moe.experts import expert, swiglu_bf16
from vllm_torchtpu.megakernel.core.modules.moe.params import MoEDebug, MoEParams
from vllm_torchtpu.megakernel.core.ops import (
    BF16,
    F32,
    I32,
    round_bf16,
    round_up,
    silu_mul,
)
from vllm_torchtpu.megakernel.core.weights.eplb import (
    default_eplb_cores,
    encode_eplb_ecopy,
)
from vllm_torchtpu.megakernel.core.weights.ops import JaxArrayOps, slice_alias_targets


def _run_symbolic_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    partials: list[np.ndarray],
    *,
    R: int,
    HIER: int,
    RSAG: bool,
) -> list[np.ndarray]:
    """Execute real `AllReduceRing` across `R` ranks on Z3 symbolic partials."""
    cp = _tiny_cp(R=R, HIER=HIER, RSAG=RSAG, WAR=True)
    fabric = _MultiRankFabric(R)
    scrs = [_alloc_rank_scratch(r, cp, fabric) for r in range(R)]
    fabric.scrs = scrs
    barrier = threading.Barrier(R)
    z3_lock = threading.Lock()

    def synced_ar_round(self: AllReduceRing, slot: Any, rnd_i: int) -> None:
        descs = self.ar_copies(slot, rnd_i)
        for d in descs:
            d.start()
        z3_lock.release()
        barrier.wait()
        z3_lock.acquire()
        for d in descs:
            d.wait_recv()
        z3_lock.release()
        barrier.wait()
        z3_lock.acquire()

    monkeypatch.setattr(ring_mod, "jnp", _SymJnp)
    monkeypatch.setattr(
        ring_mod, "lax", SimpleNamespace(rem=lambda a, b: int(a) % int(b))
    )
    monkeypatch.setattr(
        ring_mod,
        "pl",
        SimpleNamespace(
            DeviceIdType=SimpleNamespace(MESH="MESH"),
            when=lambda cond: (lambda fn: fn() if bool(cond) else None),
        ),
    )
    monkeypatch.setattr(
        ring_mod,
        "pltpu",
        SimpleNamespace(make_async_remote_copy=fabric.make_remote_copy),
    )
    monkeypatch.setattr(ring_mod, "round_bf16", lambda x: x)
    monkeypatch.setattr(AllReduceRing, "ar_round", synced_ar_round)

    rings = [AllReduceRing(cp, scrs[r], me=r) for r in range(R)]
    outs: list[np.ndarray | None] = [None] * R
    errs: list[Exception] = []

    def worker(r: int) -> None:
        z3_lock.acquire()
        try:
            scrs[r]["res"].data[...] = z3.RealVal(0)
            tot = rings[r].allreduce(0, _SymArray(partials[r]), True)
            rings[r].add_residual(tot)
            outs[r] = scrs[r]["res"][...].data
        except Exception as exc:
            errs.append(exc)
        finally:
            if z3_lock.locked():
                z3_lock.release()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(R)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, errs[0]
    for r in range(R):
        rings[r].drain_sends()
    assert not fabric.errors
    return [o for o in outs if o is not None]


@pytest.mark.parametrize(
    ("R", "HIER", "RSAG", "round_inter"),
    [
        (2, 0, False, True),
        (2, 0, False, False),
        (4, 0, True, True),
        (4, 3, False, True),
    ],
    ids=["r2_flat_bf16", "r2_flat_f32", "r4_rsag_bf16", "r4_hier3_bf16"],
)
def test_e2e_tp_swiglu_mlp_with_allreduce_matches_single_rank(
    monkeypatch: pytest.MonkeyPatch,
    R: int,
    HIER: int,
    RSAG: bool,
    round_inter: bool,
) -> None:
    """Prove end-to-end TP `slice_alias_targets -> SwiGLU -> AllReduceRing == R=1`.

    Proves (via Jaxpr-to-Z3 + multi-rank symbolic `AllReduceRing`):
      For all real inputs `(X, W_gate_up, W_down)` with `B=2`, `H=R`, `I=8`:
      sharding `W_gate_up` column-wise (`shard_axis=-1`) and `W_down` row-wise
      (`shard_axis=0`) via production `slice_alias_targets`, executing per-rank
      `silu_mul` + row-parallel projection, and summing via production
      `AllReduceRing` yields the exact same output on every rank `r in 0..R-1`
      as single-rank (`R=1`) global SwiGLU MLP, with zero remote-DMA races.
    """
    B, H, inter = 2, max(R, 2), 8
    ops = JaxArrayOps()
    ufs = Z3UFs()

    gate_decl = HFParamDecl(
        name="gate",
        hf_name="gate.weight",
        shape=(H, inter),
        dtype=F32,
        transform=ParamTransform(shard_axis=-1),
    )
    up_decl = HFParamDecl(
        name="up",
        hf_name="up.weight",
        shape=(H, inter),
        dtype=F32,
        transform=ParamTransform(shard_axis=-1),
    )
    down_decl = HFParamDecl(
        name="down",
        hf_name="down.weight",
        shape=(inter, H),
        dtype=F32,
        transform=ParamTransform(shard_axis=0),
    )
    gu_alias = VLLMAlias(
        source="gate_up",
        targets=("gate", "up"),
        shard_axis=-1,
        already_sharded=False,
        already_fp8=False,
    )
    down_alias = VLLMAlias(
        source="down",
        targets=("down",),
        shard_axis=0,
        already_sharded=False,
        already_fp8=False,
    )

    def run_sharded_partials(x, w_gu, w_down):
        parts = []
        for r in range(R):
            gu_r = slice_alias_targets(
                ops, gu_alias, w_gu, None, (gate_decl, up_decl), {}, R=R, tp_rank=r
            )
            dn_r = slice_alias_targets(
                ops, down_alias, w_down, None, (down_decl,), {}, R=R, tp_rank=r
            )["down"]
            mid_r = silu_mul(
                x @ gu_r["gate"], x @ gu_r["up"], round_intermediates=round_inter
            ).astype(F32)
            parts.append(mid_r @ dn_r)
        return tuple(parts)

    def run_single_rank_ref(x, w_gu, w_down):
        mid = silu_mul(
            x @ w_gu[:, :inter], x @ w_gu[:, inter:], round_intermediates=round_inter
        ).astype(F32)
        return mid @ w_down

    shapes = [
        jnp.zeros((B, H), F32),
        jnp.zeros((H, 2 * inter), F32),
        jnp.zeros((inter, H), F32),
    ]
    j_sh = jax.make_jaxpr(run_sharded_partials)(*shapes)
    j_ref = jax.make_jaxpr(run_single_rank_ref)(*shapes)
    sym_args = [
        make_sym_tensor("x", (B, H), F32),
        make_sym_tensor("w_gu", (H, 2 * inter), F32),
        make_sym_tensor("w_down", (inter, H), F32),
    ]
    part_syms = [t.data for t in eval_jaxpr_z3(j_sh, sym_args, ufs)]
    ref_sym = eval_jaxpr_z3(j_ref, sym_args, ufs)[0]

    # Run real `AllReduceRing` across `R` concurrent ranks on symbolic partials.
    ar_outs = _run_symbolic_allreduce(monkeypatch, part_syms, R=R, HIER=HIER, RSAG=RSAG)
    for r in range(R):
        s = z3.Solver()
        diffs = [
            ar_outs[r][b, c] != ref_sym.data[b, c] for b in range(B) for c in range(H)
        ]
        s.add(z3.Or(*diffs))
        assert s.check() == z3.unsat, f"TP E2E mismatch on rank {r}"


@pytest.mark.parametrize(("B", "T"), [(2, 1), (4, 2)], ids=["decode", "verify"])
def test_e2e_tp_gdn_layer_matches_single_rank(B: int, T: int) -> None:
    """Prove end-to-end TP (`R=2`) GDN layer equals single-rank (`R=1`) full GDN.

    Proves (via Jaxpr-to-Z3 on production `slice_alias_targets`, `conv_step`,
    and `gdn_rec`):
      With global `KH=2, VH=4, KD=1, VD=2`, sharding `W_qkv` via
      `channel_splits=(2, 2, 8)`, `W_z` / `alog` / `dtb` / `conv_w` / `rec_in`
      across `R=2` ranks (`kh=1, vh=2` per rank), and `W_out` row-wise
      (`shard_axis=0`), running `conv_step -> gdn_rec -> @ W_out_r` per rank
      and summing across ranks equals single-rank full-head GDN for:
        1. Output hidden state `sum_r (mix_r @ W_out_r) == mix_full @ W_out`.
        2. Updated recurrent states (re-interleaved across ranks per token).
    """
    R = 2
    NS = B // T
    H = 2
    KH_G, VH_G, KD, VD = 2, 4, 1, 2
    Q_G, K_G, V_G = KH_G * KD, KH_G * KD, VH_G * VD
    QKV_G = Q_G + K_G + V_G  # 12
    Z_G = VH_G * VD  # 8
    ops = JaxArrayOps()
    ufs = Z3UFs()

    def make_gdn_params(kh: int, vh: int) -> tuple[Any, GDNParams]:
        qkv = 2 * kh * KD + vh * VD
        z = vh * VD
        ba = qkv + z
        ba_pad = 2 * vh
        gp = GDNParams(
            kh=kh,
            vh=vh,
            KD=KD,
            VD=VD,
            QKV=qkv,
            Z=z,
            BA=ba,
            A_OFF=ba + vh,
            BA_PAD=ba_pad,
            NLI=ba + ba_pad,
            H=H,
            CR=round_up(3 * B, 8),
            HR=round_up(3 + T, 8),
            GCH=False,
            CB=B,
            NF=1,
            TR=0,
            NCH=1,
            NRB=1,
            CBV=B * vh,
            NGDN=1,
            eps=1e-6,
            zero_centered_norm=True,
            GPR=False,
            in_scaled=False,
            out_scaled=False,
        )
        ex = SimpleNamespace(R=1, B=B, T=T, NS=NS, VER=(T > 1), interpret=True)
        return ex, gp

    def exec_gdn_rank(gp, ex, ybuf, conv_in, rec_in, cw, alog, dtb, gnw):
        if T == 1:
            c_flat = jnp.swapaxes(conv_in, 0, 1).reshape(3 * B, gp.QKV)
            c_pad = jnp.pad(c_flat, ((0, gp.CR - 3 * B), (0, 0)))
        else:
            c_pad = jnp.pad(conv_in, ((0, 0), (0, gp.HR - 3), (0, 0)))
        recb_init = jnp.zeros((B * gp.vh, KD, VD), dtype=BF16)
        if ex.VER:
            for s_ in range(NS):
                recb_init = recb_init.at[s_ * T * gp.vh : (s_ * T + 1) * gp.vh].set(
                    rec_in[s_ * gp.vh : (s_ + 1) * gp.vh]
                )
        else:
            recb_init = rec_in
        scr = {
            "convb": JaxRef(c_pad),
            "ub": JaxRef(jnp.zeros((NS, T, gp.QKV), F32)),
            "sm": JaxRef(cw[None, None, :]),
            "st_sem": None,
            "recb": JaxRef(recb_init),
            "sbuf": JaxRef(jnp.zeros((gp.vh, KD, VD), F32)),
            "mix": JaxRef(jnp.zeros((B, gp.Z), F32)),
        }
        sm_map = {"alog": alog[None, :], "dtb": dtb[None, :], "gnorm": gnw[None, :]}
        stream = SimpleNamespace(sp=SimpleNamespace(lay={"conv": (0, 4 * gp.QKV)}))
        ctx = SimpleNamespace(
            ex=ex,
            scr=scr,
            ST={},
            O={},
            raw_refs=None,
            skip=frozenset({"gdn_state"}),
            sc=lambda *_: contextlib.nullcontext(),
            stream=stream,
            sm=lambda _slot, name: sm_map[name],
        )
        u = conv_step(ctx, gp, o=0, slot=0, ybuf=ybuf)
        gdn_rec(ctx, gp, u, ybuf, slot=0)
        return scr["mix"].val, scr["recb"].val

    # Weight declarations for production `slice_alias_targets`.
    qkv_decl = HFParamDecl(
        name="w_qkv",
        hf_name="w_qkv",
        shape=(H, QKV_G),
        dtype=F32,
        transform=ParamTransform(channel_splits=(Q_G, K_G, V_G)),
    )
    z_decl = HFParamDecl(
        name="w_z",
        hf_name="w_z",
        shape=(H, Z_G),
        dtype=F32,
        transform=ParamTransform(shard_axis=-1),
    )
    out_decl = HFParamDecl(
        name="w_out",
        hf_name="w_out",
        shape=(Z_G, H),
        dtype=F32,
        transform=ParamTransform(shard_axis=0),
    )
    qkv_alias = VLLMAlias(
        source="qkv",
        targets=("w_qkv",),
        shard_axis=-1,
        already_sharded=False,
        already_fp8=False,
    )
    z_alias = VLLMAlias(
        source="z",
        targets=("w_z",),
        shard_axis=-1,
        already_sharded=False,
        already_fp8=False,
    )
    out_alias = VLLMAlias(
        source="out",
        targets=("w_out",),
        shard_axis=0,
        already_sharded=False,
        already_fp8=False,
    )
    cw_decl = HFParamDecl(
        name="cw",
        hf_name="cw",
        shape=(4, QKV_G),
        dtype=F32,
        transform=ParamTransform(channel_splits=(Q_G, K_G, V_G)),
    )
    cw_alias = VLLMAlias(
        source="cw",
        targets=("cw",),
        shard_axis=-1,
        already_sharded=False,
        already_fp8=False,
    )

    def run_sharded_r2(
        x, w_qkv, w_z, b_in, a_in, w_out, conv_in, rec_in, cw, alog, dtb, gnw
    ):
        ex_r, gp_r = make_gdn_params(KH_G // R, VH_G // R)
        vh_r = VH_G // R
        hid_sum = jnp.zeros((B, H), F32)
        rec_per_rank = []
        # Shard `conv_in` [NS, 3, QKV_G] by `(Q_G, K_G, V_G)` splits.
        c_q = conv_in[:, :, :Q_G]
        c_k = conv_in[:, :, Q_G : Q_G + K_G]
        c_v = conv_in[:, :, Q_G + K_G :]
        rec_4d = rec_in.reshape(NS, VH_G, KD, VD)
        for r in range(R):
            wq_r = slice_alias_targets(
                ops, qkv_alias, w_qkv, None, (qkv_decl,), {}, R=R, tp_rank=r
            )["w_qkv"]
            wz_r = slice_alias_targets(
                ops, z_alias, w_z, None, (z_decl,), {}, R=R, tp_rank=r
            )["w_z"]
            wo_r = slice_alias_targets(
                ops, out_alias, w_out, None, (out_decl,), {}, R=R, tp_rank=r
            )["w_out"]
            cw_r = slice_alias_targets(
                ops, cw_alias, cw, None, (cw_decl,), {}, R=R, tp_rank=r
            )["cw"].reshape(-1)
            q_r, k_r, v_r = Q_G // R, K_G // R, V_G // R
            conv_r = jnp.concatenate(
                [
                    c_q[:, :, r * q_r : (r + 1) * q_r],
                    c_k[:, :, r * k_r : (r + 1) * k_r],
                    c_v[:, :, r * v_r : (r + 1) * v_r],
                ],
                axis=-1,
            )
            rec_r = rec_4d[:, r * vh_r : (r + 1) * vh_r, :, :].reshape(
                NS * vh_r, KD, VD
            )
            ybuf_r = jnp.concatenate(
                [
                    x @ wq_r,
                    x @ wz_r,
                    b_in[:, r * vh_r : (r + 1) * vh_r],
                    a_in[:, r * vh_r : (r + 1) * vh_r],
                ],
                axis=-1,
            )
            mix_r, rec_out_r = exec_gdn_rank(
                gp_r,
                ex_r,
                ybuf_r,
                conv_r,
                rec_r,
                cw_r,
                alog[r * vh_r : (r + 1) * vh_r],
                dtb[r * vh_r : (r + 1) * vh_r],
                gnw,
            )
            hid_sum = hid_sum + (mix_r @ wo_r)
            rec_per_rank.append(rec_out_r.reshape(B, vh_r, KD, VD))
        rec_rebuilt = jnp.concatenate(rec_per_rank, axis=1).reshape(B * VH_G, KD, VD)
        return hid_sum, rec_rebuilt

    def run_global_r1(
        x, w_qkv, w_z, b_in, a_in, w_out, conv_in, rec_in, cw, alog, dtb, gnw
    ):
        ex_g, gp_g = make_gdn_params(KH_G, VH_G)
        ybuf_g = jnp.concatenate([x @ w_qkv, x @ w_z, b_in, a_in], axis=-1)
        mix_g, rec_out_g = exec_gdn_rank(
            gp_g, ex_g, ybuf_g, conv_in, rec_in, cw.reshape(-1), alog, dtb, gnw
        )
        return mix_g @ w_out, rec_out_g

    shapes = [
        jnp.zeros((B, H), F32),
        jnp.zeros((H, QKV_G), F32),
        jnp.zeros((H, Z_G), F32),
        jnp.zeros((B, VH_G), F32),
        jnp.zeros((B, VH_G), F32),
        jnp.zeros((Z_G, H), F32),
        jnp.zeros((NS, 3, QKV_G), F32),
        jnp.zeros((NS * VH_G, KD, VD), BF16),
        jnp.zeros((4, QKV_G), F32),
        jnp.zeros((VH_G,), F32),
        jnp.zeros((VH_G,), F32),
        jnp.zeros((VD,), F32),
    ]
    j_r2 = jax.make_jaxpr(run_sharded_r2)(*shapes)
    j_r1 = jax.make_jaxpr(run_global_r1)(*shapes)
    sym_args = [
        make_sym_tensor("x", (B, H), F32),
        make_sym_tensor("w_qkv", (H, QKV_G), F32),
        make_sym_tensor("w_z", (H, Z_G), F32),
        make_sym_tensor("b_in", (B, VH_G), F32),
        make_sym_tensor("a_in", (B, VH_G), F32),
        make_sym_tensor("w_out", (Z_G, H), F32),
        make_sym_tensor("conv_in", (NS, 3, QKV_G), F32),
        make_sym_tensor("rec_in", (NS * VH_G, KD, VD), BF16),
        make_sym_tensor("cw", (4, QKV_G), F32),
        make_sym_tensor("alog", (VH_G,), F32),
        make_sym_tensor("dtb", (VH_G,), F32),
        make_sym_tensor("gnw", (VD,), F32),
    ]
    hid_r2, rec_r2 = eval_jaxpr_z3(j_r2, sym_args, ufs)
    hid_r1, rec_r1 = eval_jaxpr_z3(j_r1, sym_args, ufs)
    assert_tensors_equivalent(hid_r2, hid_r1, label=f"e2e_tp_gdn(T={T}).hidden")
    assert_tensors_equivalent(rec_r2, rec_r1, label=f"e2e_tp_gdn(T={T}).rec")


@pytest.mark.parametrize(
    "hits",
    [
        # Imbalanced hits: expert 1 (rank 0, unreplicated) loads rank 0 first
        # (`rload=[1, 0]`), so replicated expert 0 is offloaded by Po2C onto
        # rank 1's redundant slot `w = ER + 0 = 2`.
        ((1, 0), (1, 2)),
        # Both tokens pick identical experts across both ranks.
        ((0, 3), (0, 3)),
    ],
    ids=["replica_offload", "shared_hits"],
)
def test_e2e_ep_eplb_moe_layer_matches_single_rank(
    monkeypatch: pytest.MonkeyPatch,
    hits: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    """Prove end-to-end EP + EPLB (`default_eplb_cores` -> `encode_eplb_ecopy` ->
    Po2C -> per-rank `moe/experts.py:expert` -> sum) matches global `moe_reference`.

    Proves (via Jaxpr-to-Z3):
      For all real activations `xb`, router weights `wn`, expert weights
      `W_e13`/`W_e2`, and scales `W_es` (`R=2, ER=2, EXTRA=1, E=4, B=2, TOPK=2`),
      placing primary and redundant experts on each rank via production
      `default_eplb_cores`, encoding `ecopy` via production `encode_eplb_ecopy`,
      dispatching via Po2C, executing production `expert` on each rank's
      physical `[EW, ...]` weight table, and summing across ranks equals the
      single-rank global MoE computation over all `E=4` experts.
    """
    R, ER, EXTRA, B, TOPK = 2, 2, 1, 2, 2
    E, EW = R * ER, ER + EXTRA
    H, IR = 4, 2
    ufs = Z3UFs()

    g = SimpleNamespace(
        L=1,
        E=E,
        moe_tp=False,
        ER=lambda _r: ER,
        EW=lambda _r: EW,
    )
    cores_l0 = default_eplb_cores(g, R)[0]  # [R][EW]
    ecopy = [int(x) for x in encode_eplb_ecopy(g, R, [cores_l0])[0].tolist()]

    # Execute the exact Po2C multi-rank dispatch algorithm from `moe/dedup.py`.
    def po2c_dispatch() -> tuple[list[list[int]], list[list[int]]]:
        rload = [0] * R
        seen = [False] * E
        elist_r: list[list[int]] = [[] for _ in range(R)]
        wlist_r: list[list[int]] = [[] for _ in range(R)]
        for b in range(B):
            for k in range(TOPK):
                e = hits[b][k]
                if seen[e]:
                    continue
                seen[e] = True
                r0 = e // ER
                c_val = ecopy[e]
                if c_val > 0:
                    c0 = c_val - 1
                    r1, slot_k = divmod(c0, EXTRA)
                    pick_r1 = rload[r1] < rload[r0]
                    dst_r = r1 if pick_r1 else r0
                    dst_w = (ER + slot_k) if pick_r1 else (e - r0 * ER)
                else:
                    dst_r = r0
                    dst_w = e - r0 * ER
                rload[dst_r] += 1
                elist_r[dst_r].append(e)
                wlist_r[dst_r].append(dst_w)
        return elist_r, wlist_r

    elist_r, wlist_r = po2c_dispatch()
    # Sanity check: replica_offload scenario must actually exercise a replica slot.
    if hits == ((1, 0), (1, 2)):
        assert any(w >= ER for ws in wlist_r for w in ws)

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

    def run_rank_experts(r: int, xb, wn_masked, w13_phys, w2_phys, wes_phys):
        el, wl = elist_r[r], wlist_r[r]
        n_hit = len(el)
        if n_hit == 0:
            return jnp.zeros((B, H), F32)
        TE, NSS = 2, 4
        mp = MoEParams(
            H=H,
            E=E,
            TOPK=TOPK,
            IR=IR,
            ISR=IR,
            ER=ER,
            EW=EW,
            EXTRA=EXTRA,
            CH=H,
            T13=1,
            T2=1,
            TE=TE,
            NBE=4,
            NSS=NSS,
            PIPE=False,
            PIPE_EP=False,
            LAZY_MOE=False,
            N_MOE=1,
            ECOPY=True,
            moe_tp=False,
            stack_e=True,
            topk_packed=False,
            topk_lanes=False,
            route_vec=False,
            r2_direct_store=False,
            unroll=False,
            group_rel=False,
            ecopy_opt=0,
            eps=1e-6,
            zero_centered_norm=True,
        )
        ex = SimpleNamespace(B=B, MR=B, MB=B, R=R)
        scr: dict[str, Any] = {
            "xb": JaxRef(xb),
            "xb2": JaxRef(jnp.zeros((B, IR), BF16)),
            "acc": JaxRef(jnp.zeros((B, max(H, 2 * IR)), F32)),
            "acc13": JaxRef(jnp.zeros((B, 2 * IR), F32)),
            "part": JaxRef(jnp.zeros((B, H), F32)),
            "wn": JaxRef(wn_masked),
            "elist": JaxRef(jnp.array(el, dtype=I32)),
            "es": JaxRef(jnp.zeros((NSS, 1, 2 * IR + H), F32)),
        }
        monkeypatch.setattr(
            exp_mod,
            "etake",
            lambda _m, kind, u, _w13=w13_phys, _w2=w2_phys, _wl=wl: (
                JaxRef(_w13[_wl[u // TE]])
                if kind == "e13"
                else JaxRef(_w2[_wl[u // TE]])
            ),
        )

        def _es_wait(_m: Any, i: int, _wes=wes_phys, _wl=wl) -> None:
            scr["es"][i % NSS] = _wes[_wl[i]]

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
        W = {"es": wes_phys}
        ctx = SimpleNamespace(ex=ex, scr=scr, W=W)
        m = MoEEmit(
            ctx=ctx,
            ex=ex,
            mp=mp,
            dbg=MoEDebug(),
            W=W,
            scr=scr,
            me=jnp.int32(r),
            skip=frozenset(),
            sc=lambda *_: contextlib.nullcontext(),
            stream=stream,
            sp=None,
            tk={"e13": H, "e2": IR},
            EM=E - 1,
            FLT_MIN=jnp.float32(1e-38),
            lane128=jax.lax.broadcasted_iota(I32, (B, 4), 1),
            lane_e8=jax.lax.broadcasted_iota(I32, (B, E), 1),
            row8=jax.lax.broadcasted_iota(I32, (B, 1), 0),
        )
        for idx in range(n_hit):
            expert(m, 0, idx, 0)
        return scr["part"].val

    # Build routing mask `[B, E]` matching `hits`.
    mask_np = np.zeros((B, E), dtype=np.float32)
    for b in range(B):
        for k in range(TOPK):
            mask_np[b, hits[b][k]] = 1.0
    mask_j = jnp.asarray(mask_np, dtype=F32)

    def run_sharded_ep(xb, wn_raw, w13_g, w2_g, wes_g):
        wn = wn_raw * mask_j
        # Build each rank's physical `[EW, ...]` table from `default_eplb_cores`.
        tot = jnp.zeros((B, H), F32)
        for r in range(R):
            idxs = jnp.array(cores_l0[r], dtype=I32)
            w13_r = w13_g[idxs]
            w2_r = w2_g[idxs]
            wes_r = wes_g[idxs]
            tot = tot + run_rank_experts(r, xb, wn, w13_r, w2_r, wes_r)
        return tot

    def run_global_ref(xb, wn_raw, w13_g, w2_g, wes_g):
        wn = wn_raw * mask_j
        part = jnp.zeros((B, H), F32)
        for e_i in range(E):
            g13 = (xb.astype(F32) @ w13_g[e_i].astype(F32)) * wes_g[e_i, 0, : 2 * IR]
            mid = swiglu_bf16(g13, IR).astype(BF16).astype(F32)
            y = round_bf16((mid @ w2_g[e_i].astype(F32)) * wes_g[e_i, 0, 2 * IR :])
            part = part + y * wn[:, e_i : e_i + 1]
        return part

    shapes = [
        jnp.zeros((B, H), BF16),
        jnp.zeros((B, E), F32),
        jnp.zeros((E, H, 2 * IR), BF16),
        jnp.zeros((E, IR, H), BF16),
        jnp.zeros((E, 1, 2 * IR + H), F32),
    ]
    j_ep = jax.make_jaxpr(run_sharded_ep)(*shapes)
    j_ref = jax.make_jaxpr(run_global_ref)(*shapes)
    sym_args = [
        make_sym_tensor("xb", (B, H), BF16),
        make_sym_tensor("wn", (B, E), F32),
        make_sym_tensor("w13", (E, H, 2 * IR), BF16),
        make_sym_tensor("w2", (E, IR, H), BF16),
        make_sym_tensor("wes", (E, 1, 2 * IR + H), F32),
    ]
    assert_tensors_equivalent(
        eval_jaxpr_z3(j_ep, sym_args, ufs)[0],
        eval_jaxpr_z3(j_ref, sym_args, ufs)[0],
        label=f"e2e_ep_eplb({hits})",
    )


@pytest.mark.parametrize("nb", [3, 1], ids=["balanced_3pages", "rank1_empty_1page"])
@pytest.mark.parametrize("gq", [False, True], ids=["slab_merge", "gq_merge"])
def test_e2e_gqa_split_kv_and_kv_repeat_matches_single_rank(nb: int, gq: bool) -> None:
    """Prove end-to-end Split-KV + `kv_repeat` + `split_merge` + `att_new` == `G=1`.

    Proves (via Jaxpr-to-Z3 + Z3 Real algebra):
      1. `kv_repeat` (`NKV=2, R=4 -> G=2` ranks per KV head): production
         `slice_alias_targets(..., kv_repeat=True)` gives both ranks in group 0
         (`r in {0, 1}`) identical `W_k`/`W_v` weights for KV head 0.
      2. Partitioning `nb` historical KV tokens across `G=2` ranks via the
         exact `build_worklist` stride rule (`t0 = (gi + G - (b % G)) % G`,
         step `G`), running each rank's online softmax, merging via production
         `split_merge` + `att_new` (both `GQ=False` and `GQ=True`), produces
         the exact same output as single-rank (`G=1`) global attention over all
         `nb` historical tokens + new token (including `nb=1` where rank 1 is
         empty).
    """
    G, NS, T, nh, HD = 2, 1, 1, 2, 256
    B = NS * T
    NKV, R = 2, 4
    H_in = 2
    ops = JaxArrayOps()
    ufs = Z3UFs()

    # 1) Verify `kv_repeat` produces identical K/V weights for both ranks in group 0.
    kv_decl = HFParamDecl(
        name="k_proj",
        hf_name="k_proj.weight",
        shape=(NKV, H_in, 4),
        dtype=F32,
        transform=ParamTransform(kv_repeat=True),
    )
    kv_alias = VLLMAlias(
        source="k_proj",
        targets=("k_proj",),
        shard_axis=-1,
        already_sharded=False,
        already_fp8=False,
    )
    j_r0 = jax.make_jaxpr(
        lambda w: slice_alias_targets(
            ops, kv_alias, w, None, (kv_decl,), {}, R=R, tp_rank=0
        )["k_proj"]
    )(jnp.zeros((H_in, NKV * 4), F32))
    j_r1 = jax.make_jaxpr(
        lambda w: slice_alias_targets(
            ops, kv_alias, w, None, (kv_decl,), {}, R=R, tp_rank=1
        )["k_proj"]
    )(jnp.zeros((H_in, NKV * 4), F32))
    sym_wk = [make_sym_tensor("w_k", (H_in, NKV * 4), F32)]
    assert_tensors_equivalent(
        eval_jaxpr_z3(j_r0, sym_wk, ufs)[0],
        eval_jaxpr_z3(j_r1, sym_wk, ufs)[0],
        label="e2e_gqa.kv_repeat_group0",
    )

    # 2) Build exact `build_worklist` page partition for `b=0, TS=G=2`.
    rank_pages: list[list[int]] = []
    for gi in range(G):
        t0 = (gi + G - (0 % G)) % G
        cnt = max(0, nb - t0 + G - 1) // G
        rank_pages.append([t0 + j * G for j in range(cnt)])

    # Verify via production `split_merge` + `att_new` that merging the two ranks'
    # online-softmax states equals single-rank global attention over all `nb` pages
    # plus the new token! Use compact 2-symbol broadcast over 128-lane halves for
    # instant Z3 solving while exercising the real HD=256 `GQ` layout.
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

    def run_split_kv(e_pages, v_pages_2, q_2, knew_2, vnew_2, gate_2):
        # `e_pages`: [nb, nh] positive exp-weights (`exp(score)`),
        # `v_pages_2`: [nb, 2] compact values broadcast to [nb, HD].
        v_pages = jnp.repeat(v_pages_2, 128, axis=-1)
        q_full = jnp.repeat(q_2, 128, axis=-1)  # [nh, HD]
        knew = jnp.repeat(knew_2, 128, axis=-1)  # [1, HD]
        vnew = jnp.repeat(vnew_2, 128, axis=-1)  # [1, HD]
        gate = jnp.repeat(gate_2, 128, axis=-1).reshape(B, nh * HD)

        # Each rank computes its local online-softmax `(m_g, l_g, a_g)` over its
        # `build_worklist` pages (`m_g = 0.0` if non-empty, `-1e30` if empty).
        m_parts = []
        l_parts = []
        a_parts = []
        for gi in range(G):
            pgs = rank_pages[gi]
            if not pgs:
                m_parts.append(jnp.full((nh,), -1e30, F32))
                l_parts.append(jnp.zeros((nh,), F32))
                a_parts.append(jnp.zeros((nh, HD), F32))
            else:
                l_g = sum(e_pages[p] for p in pgs)
                a_g = sum(e_pages[p][:, None] * v_pages[p][None, :] for p in pgs)
                m_parts.append(jnp.zeros((nh,), F32))
                l_parts.append(l_g)
                a_parts.append(a_g)

        if gq:
            pri = jnp.zeros((G, NS + 1, ap.QG, HD), F32)
            for gi in range(G):
                pri = pri.at[gi, 0].set(a_parts[gi])
                pri = pri.at[gi, NS, :, :128].set(
                    jnp.broadcast_to(m_parts[gi][:, None], (nh, 128))
                )
                pri = pri.at[gi, NS, :, 128:].set(
                    jnp.broadcast_to(l_parts[gi][:, None], (nh, 128))
                )
            qg = jnp.zeros((1, ap.NHH, ap.QVR, 128), F32)
            for j in range(ap.NHH):
                qg = qg.at[0, j, :nh, :].set(q_full[:, j * 128 : (j + 1) * 128])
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
            return scr["mix"].val.reshape(B, nh, 2, 128)[:, :, :, 0]

        # Non-GQ path (`split_merge` + `att_new`).
        pri = jnp.zeros((G, B, 8, ap.PW), F32)
        lane_pw = jax.lax.broadcasted_iota(I32, (nh, 128), 1)
        for gi in range(G):
            pri = pri.at[gi, 0, :nh, :HD].set(a_parts[gi])
            mb = jnp.broadcast_to(m_parts[gi][:, None], (nh, 128))
            lb = jnp.broadcast_to(l_parts[gi][:, None], (nh, 128))
            pri = pri.at[gi, 0, :nh, HD : ap.PW].set(jnp.where(lane_pw < 64, mb, lb))
        qg = jnp.zeros((G, B, 8, HD), F32).at[0, 0, :nh, :].set(q_full)
        am_arr = (
            jnp.zeros((NS, ap.TQ, 128), F32)
            .at[0, :nh]
            .set(jnp.broadcast_to(m_parts[0][:, None], (nh, 128)))
        )
        al_arr = (
            jnp.zeros((NS, ap.TQ, 128), F32)
            .at[0, :nh]
            .set(jnp.broadcast_to(l_parts[0][:, None], (nh, 128)))
        )
        aacc_arr = jnp.zeros((NS, ap.TQ, HD), F32).at[0, :nh].set(a_parts[0])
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
        return scr["mix"].val.reshape(B, nh, 2, 128)[:, :, :, 0]

    def run_single_rank_global(e_pages, v_pages_2, q_2, knew_2, vnew_2, gate_2):
        v_pages = jnp.repeat(v_pages_2, 128, axis=-1)
        q_full = jnp.repeat(q_2, 128, axis=-1)
        knew = jnp.repeat(knew_2, 128, axis=-1)
        vnew = jnp.repeat(vnew_2, 128, axis=-1)
        gate = jnp.repeat(gate_2, 128, axis=-1).reshape(B, nh * HD)

        # Global single-rank state over ALL `nb` pages (`m = 0.0`).
        l_tot = sum(e_pages[p] for p in range(nb))[:, None]  # [nh, 1]
        a_tot = sum(e_pages[p][:, None] * v_pages[p][None, :] for p in range(nb))
        m_tot = jnp.zeros((nh, 1), F32)
        s_new = jnp.sum(q_full * knew, axis=-1, keepdims=True)
        mn = jnp.maximum(m_tot, s_new)
        al = jnp.exp(m_tot - mn)
        pn = jnp.exp(s_new - mn)
        ln = l_tot * al + pn
        an = a_tot * al + pn * vnew
        ob = round_bf16(an / ln)
        g_sig = round_bf16(jax.nn.sigmoid(gate)).reshape(nh, HD)
        out = round_bf16(ob * g_sig).reshape(B, nh * HD)
        return out.reshape(B, nh, 2, 128)[:, :, :, 0]

    shapes = [
        jnp.zeros((nb, nh), F32),
        jnp.zeros((nb, 2), F32),
        jnp.zeros((nh, 2), F32),
        jnp.zeros((1, 2), F32),
        jnp.zeros((1, 2), F32),
        jnp.zeros((nh, 2), F32),
    ]
    j_sp = jax.make_jaxpr(run_split_kv)(*shapes)
    j_g1 = jax.make_jaxpr(run_single_rank_global)(*shapes)
    sym_args = [
        make_sym_tensor("e_pg", (nb, nh), F32),
        make_sym_tensor("v_pg", (nb, 2), F32),
        make_sym_tensor("q", (nh, 2), F32),
        make_sym_tensor("knew", (1, 2), F32),
        make_sym_tensor("vnew", (1, 2), F32),
        make_sym_tensor("gate", (nh, 2), F32),
    ]
    # When `nb == 1`, rank 1 is empty with `m1 = -1e30`; constrain `exp(0.0) == 1.0`
    # and `exp(-1e30 - 0.0) == 0.0` (exact in IEEE-754 float32) so Z3 evaluates the
    # empty-rank merge weight cleanly without approximating `exp`.
    exp_uf = ufs.exp
    assumptions = [
        exp_uf(z3.RealVal(0)) == z3.RealVal(1),
        exp_uf(z3.RealVal(-1e30)) == z3.RealVal(0),
    ]
    assert_tensors_equivalent(
        eval_jaxpr_z3(j_sp, sym_args, ufs)[0],
        eval_jaxpr_z3(j_g1, sym_args, ufs)[0],
        assumptions=assumptions,
        label=f"e2e_gqa_split_kv(nb={nb},gq={gq})",
    )
