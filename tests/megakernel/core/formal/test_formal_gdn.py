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
"""Formal verification proofs for `megakernel/core/modules/gdn`.

Properties proved in this module:
  1. `test_gdn_rec_matches_reference`:
     Symbolic equivalence of `gdn_rec` (un-chunked recurrence) vs reference
     for decode (`T=1`) and speculative verify (`T=2`) over all real inputs.
  2. `test_gdn_rec_chunked_matches_reference`:
     Symbolic equivalence of `gdn_rec_chunked` (both key-major and head-major
     VMEM layouts, `T=1` and `T=2`) vs reference over all real inputs.
  3. `test_gdn_conv_step_matches_reference`:
     Symbolic equivalence of `conv_step` causal 4-tap convolution output `u`
     and updated convolution history state for `T=1` and `T=2`.
  4. `test_gdn_accept_matches_spec_for_all_accept_counts`:
     Symbolic equivalence of `gdn_accept` checkpoint window selection for all
     symbolic accept counts `acc[s] in [0, T]`.
  5. `test_gdn_ver_tail_storage_war_free_unbounded`:
     Unbounded integer Z3 proof that VER tail-storage in-place overwrites never
     clobber unread initial states (`b1 != n - n/T + b2/T`) and stay in-bounds.
  6. `test_gdn_chunked_dma_ring_protocol`:
     Exhaustive DMA state-machine model check of `gdn_in -> gdn_rec_chunked ->
     rec_drain` proving zero races, zero deadlocks, zero leaked DMAs, and full
     chunk writeback across 99 `(B, CB, gdn_bufs)` configurations.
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
from vllm_torchtpu.megakernel.core.modules.gdn import recurrence as rec_mod
from vllm_torchtpu.megakernel.core.modules.gdn.conv import conv_step
from vllm_torchtpu.megakernel.core.modules.gdn.gate import gdn_gate_act
from vllm_torchtpu.megakernel.core.modules.gdn.params import GDNParams
from vllm_torchtpu.megakernel.core.modules.gdn.recurrence import (
    gdn_rec,
    gdn_rec_chunked,
)
from vllm_torchtpu.megakernel.core.modules.gdn.states import gdn_accept
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, round_bf16, round_up


def _make_gp(
    *,
    B: int,
    T: int,
    kh: int = 1,
    vh: int = 2,
    KD: int = 2,
    VD: int = 2,
    GCH: bool = False,
    CB: int | None = None,
    head_major: bool = False,
    gate: str = "silu",
) -> tuple[Any, GDNParams]:
    NS = B // T
    QKV = 2 * kh * KD + vh * VD
    Z = vh * VD
    BA = QKV + Z
    BA_PAD = 8
    A_OFF = BA + 4
    NLI = BA + BA_PAD
    cb = B if CB is None else CB
    nf, tr = divmod(B, cb)
    nch = nf + int(tr > 0)
    nrb = min(2, nch)
    gp = GDNParams(
        kh=kh,
        vh=vh,
        KD=KD,
        VD=VD,
        QKV=QKV,
        Z=Z,
        BA=BA,
        A_OFF=A_OFF,
        BA_PAD=BA_PAD,
        NLI=NLI,
        H=Z,
        CR=round_up(3 * B, 8),
        HR=round_up(3 + T, 8),
        GCH=GCH,
        CB=cb,
        NF=nf,
        TR=tr,
        NCH=nch,
        NRB=nrb,
        CBV=cb * vh,
        NGDN=1,
        eps=1e-6,
        zero_centered_norm=True,
        l2_eps=1e-6,
        head_major=head_major,
        gate=gate,
        in_scaled=False,
        out_scaled=False,
    )
    ex = SimpleNamespace(R=1, B=B, T=T, NS=NS, VER=(T > 1), interpret=True)
    return ex, gp


def _ref_rec_body(
    u: jax.Array,
    ybuf: jax.Array,
    rec_in: jax.Array,
    alog: jax.Array,
    dtb: jax.Array,
    gnw: jax.Array,
    *,
    gp: GDNParams,
    ex: Any,
) -> tuple[jax.Array, jax.Array]:
    """Recurrence formula matching `gdn/reference.py:gdn_reference`."""
    B, T, NS = ex.B, ex.T, ex.NS
    kh, vh, KD, VD = gp.kh, gp.vh, gp.KD, gp.VD
    QKV, Z, BA, A_OFF = gp.QKV, gp.Z, gp.BA, gp.A_OFF
    expand = vh // kh
    g_act = gdn_gate_act(gp.gate)
    gnw_b = gnw.astype(BF16)
    rec_in_seq = rec_in.reshape(NS, vh, KD, VD)
    mix_r = []
    rec_r_list = []
    rec_prev = rec_in_seq[0]
    for b in range(B):
        s_idx, t_idx = divmod(b, T)
        st_cur = rec_in_seq[s_idx].astype(F32) if t_idx == 0 else rec_prev.astype(F32)
        q = u[b, : kh * KD].reshape(kh, KD)
        k = u[b, kh * KD : 2 * kh * KD].reshape(kh, KD)
        v = u[b, 2 * kh * KD :].reshape(vh, VD)
        q = (
            q
            * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + gp.l2_eps)
            * (KD**-0.5)
        )
        k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + gp.l2_eps)
        qc = jnp.repeat(q, expand, axis=0)[:, :, None]
        kc_ = jnp.repeat(k, expand, axis=0)[:, :, None]
        beta = round_bf16(jax.nn.sigmoid(ybuf[b, BA : BA + vh]))
        a_val = ybuf[b, A_OFF : A_OFF + vh]
        decay = -jnp.exp(alog) * jax.nn.softplus(a_val + dtb)
        st_cur = st_cur * jnp.exp(decay)[:, None, None]
        pred = jnp.sum(st_cur * kc_, axis=1)
        delta = (v - pred) * beta[:, None]
        st_cur = st_cur + kc_ * delta[:, None, :]
        out_b = round_bf16(jnp.sum(st_cur * qc, axis=1))
        rec_prev = st_cur.astype(BF16)
        rec_r_list.append(rec_prev)
        val = out_b * jax.lax.rsqrt(
            jnp.mean(out_b * out_b, axis=-1, keepdims=True) + gp.eps
        )
        val = (gnw_b[None, :] * val.astype(BF16)).astype(F32)
        zz = ybuf[b, QKV : QKV + Z].reshape(vh, VD)
        mix_r.append(round_bf16(val * g_act(zz)).reshape(Z))
    return jnp.stack(mix_r, axis=0), jnp.concatenate(rec_r_list, axis=0)


@pytest.mark.parametrize(("B", "T"), [(2, 1), (4, 2)], ids=["decode", "verify"])
def test_gdn_rec_matches_reference(B: int, T: int) -> None:
    """Prove `gdn_rec` equals the GDN recurrence reference for all inputs.

    Proves (via Jaxpr-to-Z3):
      For all real-valued inputs `(u, ybuf, rec_in, alog, dtb, gnw)`, both the
      gated output `mix` and the updated recurrent state `recb` (including all
      per-step checkpoints in `T=2` verify mode) match `_ref_rec_body`, with
      identical `BF16` rounding and transcendental UF call structure.
    """
    ex, gp = _make_gp(B=B, T=T, GCH=False)
    ufs = Z3UFs()

    def run_kernel(u, ybuf, rec_in, alog, dtb, gnw):
        recb_init = jnp.zeros((B * gp.vh, gp.KD, gp.VD), dtype=BF16)
        if ex.VER:
            for s_ in range(ex.NS):
                recb_init = recb_init.at[s_ * T * gp.vh : (s_ * T + 1) * gp.vh].set(
                    rec_in[s_ * gp.vh : (s_ + 1) * gp.vh]
                )
        else:
            recb_init = rec_in
        scr = {
            "recb": JaxRef(recb_init),
            "sbuf": JaxRef(jnp.zeros((gp.vh, gp.KD, gp.VD), dtype=F32)),
            "mix": JaxRef(jnp.zeros((B, gp.Z), dtype=F32)),
            "ub": JaxRef(u.reshape(ex.NS, T, gp.QKV)),
        }
        sm_map = {"alog": alog[None, :], "dtb": dtb[None, :], "gnorm": gnw[None, :]}
        ctx = SimpleNamespace(ex=ex, scr=scr, sm=lambda _slot, name: sm_map[name])
        gdn_rec(ctx, gp, u, ybuf, slot=0)
        return scr["mix"].val, scr["recb"].val

    def run_ref(u, ybuf, rec_in, alog, dtb, gnw):
        return _ref_rec_body(u, ybuf, rec_in, alog, dtb, gnw, gp=gp, ex=ex)

    shapes = [
        jnp.zeros((B, gp.QKV), F32),
        jnp.zeros((B, gp.NLI), F32),
        jnp.zeros((ex.NS * gp.vh, gp.KD, gp.VD), BF16),
        jnp.zeros((gp.vh,), F32),
        jnp.zeros((gp.vh,), F32),
        jnp.zeros((gp.VD,), F32),
    ]
    k_j = jax.make_jaxpr(run_kernel)(*shapes)
    r_j = jax.make_jaxpr(run_ref)(*shapes)
    sym_args = [
        make_sym_tensor("u", (B, gp.QKV), F32),
        make_sym_tensor("ybuf", (B, gp.NLI), F32),
        make_sym_tensor("rec_in", (ex.NS * gp.vh, gp.KD, gp.VD), BF16),
        make_sym_tensor("alog", (gp.vh,), F32),
        make_sym_tensor("dtb", (gp.vh,), F32),
        make_sym_tensor("gnw", (gp.VD,), F32),
    ]
    k_mix, k_rec = eval_jaxpr_z3(k_j, sym_args, ufs)
    r_mix, r_rec = eval_jaxpr_z3(r_j, sym_args, ufs)
    assert_tensors_equivalent(k_mix, r_mix, label=f"gdn_rec(B={B},T={T}).mix")
    assert_tensors_equivalent(k_rec, r_rec, label=f"gdn_rec(B={B},T={T}).rec")


@pytest.mark.parametrize("head_major", [False, True], ids=["key_major", "head_major"])
@pytest.mark.parametrize(("B", "T"), [(8, 1), (8, 2)], ids=["decode", "verify"])
def test_gdn_rec_chunked_matches_reference(
    monkeypatch: pytest.MonkeyPatch, head_major: bool, B: int, T: int
) -> None:
    """Prove `gdn_rec_chunked` equals the GDN reference across layouts and modes.

    Proves (via Jaxpr-to-Z3):
      For both `head_major=False` (key-major loop) and `head_major=True`
      (head-major loop), and for both decode (`T=1`) and verify (`T=2`, with
      VER tail-storage initial states at `[CBV - CBV // T : CBV]`), `mix` and
      `recb` match `_ref_rec_body` identically for all real inputs.
    """
    ex, gp = _make_gp(B=B, T=T, GCH=True, CB=8, head_major=head_major)
    ufs = Z3UFs()

    def unroll_fori(lo: int, hi: int, body: Any, init: Any) -> Any:
        c = init
        for jj in range(lo, hi):
            c = body(jj, c)
        return c

    monkeypatch.setattr(rec_mod.lax, "fori_loop", unroll_fori)
    monkeypatch.setattr(rec_mod.pl, "multiple_of", lambda x, _m: x)

    def run_kernel(u, ybuf_rest, rec_in, alog, dtb, gnw):
        ybuf = ybuf_rest.at[:, : gp.QKV].set(u)
        recb0 = jnp.zeros((gp.CBV, gp.KD, gp.VD), dtype=BF16)
        if ex.VER:
            ni = gp.CBV // T
            recb0 = recb0.at[gp.CBV - ni : gp.CBV].set(rec_in)
        else:
            recb0 = rec_in
        scr = {
            "recb": JaxRef(recb0[None, ...]),
            "sbuf": JaxRef(jnp.zeros((gp.vh, gp.KD, gp.VD), dtype=F32)),
            "ybuf": JaxRef(ybuf),
            "mix": JaxRef(jnp.zeros((B, gp.Z), dtype=F32)),
        }
        sm_map = {"alog": alog[None, :], "dtb": dtb[None, :], "gnorm": gnw[None, :]}
        ctx = SimpleNamespace(
            ex=ex,
            scr=scr,
            skip=frozenset({"gdn_state"}),
            sc=lambda *_: contextlib.nullcontext(),
            sm=lambda _slot, name: sm_map[name],
        )
        gdn_rec_chunked(ctx, gp, o=0, slot=0)
        return scr["mix"].val, scr["recb"].val[0]

    def run_ref(u, ybuf_rest, rec_in, alog, dtb, gnw):
        ybuf = ybuf_rest.at[:, : gp.QKV].set(u)
        return _ref_rec_body(u, ybuf, rec_in, alog, dtb, gnw, gp=gp, ex=ex)

    shapes = [
        jnp.zeros((B, gp.QKV), F32),
        jnp.zeros((B, gp.NLI), F32),
        jnp.zeros((ex.NS * gp.vh, gp.KD, gp.VD), BF16),
        jnp.zeros((gp.vh,), F32),
        jnp.zeros((gp.vh,), F32),
        jnp.zeros((gp.VD,), F32),
    ]
    k_j = jax.make_jaxpr(run_kernel)(*shapes)
    r_j = jax.make_jaxpr(run_ref)(*shapes)
    sym_args = [
        make_sym_tensor("u", (B, gp.QKV), F32),
        make_sym_tensor("ybuf", (B, gp.NLI), F32),
        make_sym_tensor("rec_in", (ex.NS * gp.vh, gp.KD, gp.VD), BF16),
        make_sym_tensor("alog", (gp.vh,), F32),
        make_sym_tensor("dtb", (gp.vh,), F32),
        make_sym_tensor("gnw", (gp.VD,), F32),
    ]
    k_mix, k_rec = eval_jaxpr_z3(k_j, sym_args, ufs)
    r_mix, r_rec = eval_jaxpr_z3(r_j, sym_args, ufs)
    tag = f"gdn_rec_chunked(head_major={head_major},B={B},T={T})"
    assert_tensors_equivalent(k_mix, r_mix, label=f"{tag}.mix")
    assert_tensors_equivalent(k_rec, r_rec, label=f"{tag}.rec")


@pytest.mark.parametrize(("B", "T"), [(2, 1), (4, 2)], ids=["decode", "verify"])
def test_gdn_conv_step_matches_reference(B: int, T: int) -> None:
    """Prove `conv_step` equals causal 4-tap conv + history shift for all inputs.

    Proves (via Jaxpr-to-Z3):
      For all symbolic `(ybuf, conv_in, cw)` in decode (`T=1`, flat `[3*B, QKV]`
      history) and verify (`T=2`, padded `[NS, HR, QKV]` per-sequence history),
      the SiLU-activated conv output `u` and updated `convb` state match the
      reference tap-by-tap with identical `round_bf16` placement.
    """
    NS = B // T
    QKV = 4
    CR = round_up(3 * B, 8)
    HR = round_up(3 + T, 8)
    gp = GDNParams(
        kh=1,
        vh=1,
        KD=1,
        VD=2,
        QKV=QKV,
        Z=2,
        BA=6,
        A_OFF=10,
        BA_PAD=8,
        NLI=14,
        H=2,
        CR=CR,
        HR=HR,
        GCH=False,
        CB=B,
        NF=1,
        TR=0,
        NCH=1,
        NRB=1,
        CBV=B,
        NGDN=1,
        eps=1e-6,
        zero_centered_norm=True,
        GPR=False,
        in_scaled=False,
        out_scaled=False,
    )
    ex = SimpleNamespace(R=1, B=B, T=T, NS=NS, VER=(T > 1), interpret=True)
    ufs = Z3UFs()

    def run_kernel(ybuf, conv_in, cw):
        if T == 1:
            c_flat = jnp.swapaxes(conv_in, 0, 1).reshape(3 * B, QKV)
            c_pad = jnp.pad(c_flat, ((0, CR - 3 * B), (0, 0)))
        else:
            c_pad = jnp.pad(conv_in, ((0, 0), (0, HR - 3), (0, 0)))
        scr = {
            "convb": JaxRef(c_pad),
            "ub": JaxRef(jnp.zeros((NS, T, QKV), F32)),
            "sm": JaxRef(cw[None, None, :]),
            "st_sem": None,
        }
        stream = SimpleNamespace(sp=SimpleNamespace(lay={"conv": (0, 4 * QKV)}))
        ctx = SimpleNamespace(
            ex=ex,
            scr=scr,
            ST={},
            O={},
            raw_refs=None,
            skip=frozenset({"gdn_state"}),
            sc=lambda *_: contextlib.nullcontext(),
            stream=stream,
        )
        u = conv_step(ctx, gp, o=0, slot=0, ybuf=ybuf)
        u_out = scr["ub"].val.reshape(B, QKV) if ex.VER else u
        conv_out = scr["convb"].val[: 3 * B] if T == 1 else scr["convb"].val
        return u_out, conv_out

    def run_ref(ybuf, conv_in, cw):
        taps = [cw[t * QKV : (t + 1) * QKV] for t in range(4)]
        if T == 1:
            s0, s1, s2 = conv_in[:, 0, :], conv_in[:, 1, :], conv_in[:, 2, :]
            x_c = ybuf[:, :QKV]
            u = round_bf16(
                jax.nn.silu(s0 * taps[0] + s1 * taps[1] + s2 * taps[2] + x_c * taps[3])
            )
            return u, jnp.concatenate([s1, s2, x_c], axis=0)
        us = []
        conv_out = jnp.zeros((NS, HR, QKV), dtype=F32)
        for s_idx in range(NS):
            hist = jnp.zeros((HR, QKV), dtype=F32)
            hist = hist.at[0:3, :].set(conv_in[s_idx, 0:3, :])
            hist = hist.at[3 : 3 + T, :].set(ybuf[s_idx * T : (s_idx + 1) * T, :QKV])
            conv_out = conv_out.at[s_idx].set(hist)
            us.append(
                round_bf16(
                    jax.nn.silu(
                        hist[0:T] * taps[0]
                        + hist[1 : 1 + T] * taps[1]
                        + hist[2 : 2 + T] * taps[2]
                        + hist[3 : 3 + T] * taps[3]
                    )
                )
            )
        return jnp.concatenate(us, axis=0), conv_out

    shapes = [
        jnp.zeros((B, gp.NLI), F32),
        jnp.zeros((NS, 3, QKV), F32),
        jnp.zeros((4 * QKV,), F32),
    ]
    k_j = jax.make_jaxpr(run_kernel)(*shapes)
    r_j = jax.make_jaxpr(run_ref)(*shapes)
    sym_args = [
        make_sym_tensor("ybuf", (B, gp.NLI), F32),
        make_sym_tensor("conv_in", (NS, 3, QKV), F32),
        make_sym_tensor("cw", (4 * QKV,), F32),
    ]
    k_u, k_c = eval_jaxpr_z3(k_j, sym_args, ufs)
    r_u, r_c = eval_jaxpr_z3(r_j, sym_args, ufs)
    assert_tensors_equivalent(k_u, r_u, label=f"conv_step(B={B},T={T}).u")
    assert_tensors_equivalent(k_c, r_c, label=f"conv_step(B={B},T={T}).conv_out")


def test_gdn_accept_matches_spec_for_all_accept_counts() -> None:
    """Prove `gdn_accept` selects the exact checkpoint window for `acc in [0, T]`.

    Proves (via Jaxpr-to-Z3 with symbolic integer accept counts `acc[s]`):
      Under `0 <= acc[s] <= T` for every sequence `s`, `gdn_accept` slices
      `conv_ckpt[..., acc[s] : acc[s] + taps, :]` into the committed conv state
      and selects `rec_prev` when `acc[s] == 0` or `rec_ckpt[..., acc[s] - 1]`
      when `1 <= acc[s] <= T`, matching the specification for every tensor value
      and every combination of per-sequence accept counts simultaneously.
    """
    R, L, NS, T, taps, QKV, vh, KD, VD = 1, 1, 2, 3, 3, 2, 1, 1, 1

    def run_accept(conv_prev, rec_prev, conv_ckpt, rec_ckpt, acc):
        out = gdn_accept(
            {"conv": conv_prev, "rec": rec_prev},
            {"conv_ckpt": conv_ckpt, "rec_ckpt": rec_ckpt},
            acc,
            T=T,
            vh=vh,
            taps=taps,
        )
        return out["conv"], out["rec"]

    def run_spec(conv_prev, rec_prev, conv_ckpt, rec_ckpt, acc):
        conv_out = conv_ckpt
        rec_c = rec_ckpt.reshape(R, L, NS, T, vh, KD, VD)
        rec_p = rec_prev.reshape(R, L, NS, vh, KD, VD)
        rec_parts = []
        for s_ in range(NS):
            a = acc[s_]
            sl = jax.lax.dynamic_slice_in_dim(
                conv_ckpt[:, :, s_, :, :], a, taps, axis=-2
            )
            conv_out = conv_out.at[:, :, s_, 0:taps, :].set(sl)
            r_sel = rec_p[:, :, s_]
            for k in range(1, T + 1):
                r_sel = jnp.where(a == k, rec_c[:, :, s_, k - 1], r_sel)
            rec_parts.append(r_sel)
        rec_out = jnp.stack(rec_parts, axis=2).reshape(R, L, NS * vh, KD, VD)
        return conv_out, rec_out

    shapes = [
        jnp.zeros((R, L, NS, taps, QKV), F32),
        jnp.zeros((R, L, NS * vh, KD, VD), BF16),
        jnp.zeros((R, L, NS, taps + T, QKV), F32),
        jnp.zeros((R, L, NS * T * vh, KD, VD), BF16),
        jnp.zeros((NS,), I32),
    ]
    k_j = jax.make_jaxpr(run_accept)(*shapes)
    s_j = jax.make_jaxpr(run_spec)(*shapes)
    ufs = Z3UFs()
    sym_args = [
        make_sym_tensor("conv_prev", (R, L, NS, taps, QKV), F32),
        make_sym_tensor("rec_prev", (R, L, NS * vh, KD, VD), BF16),
        make_sym_tensor("conv_ckpt", (R, L, NS, taps + T, QKV), F32),
        make_sym_tensor("rec_ckpt", (R, L, NS * T * vh, KD, VD), BF16),
        make_sym_tensor("acc", (NS,), I32),
    ]
    acc_sym = sym_args[4]
    assumptions = [
        z3.And(acc_sym.data[i] >= 0, acc_sym.data[i] <= T) for i in range(NS)
    ]
    k_conv, k_rec = eval_jaxpr_z3(k_j, sym_args, ufs)
    s_conv, s_rec = eval_jaxpr_z3(s_j, sym_args, ufs)
    assert_tensors_equivalent(
        k_conv, s_conv, assumptions=assumptions, label="gdn_accept.conv"
    )
    assert_tensors_equivalent(
        k_rec, s_rec, assumptions=assumptions, label="gdn_accept.rec"
    )


def test_gdn_ver_tail_storage_war_free_unbounded() -> None:
    """Unbounded Z3 proof that VER tail-storage is WAR-free and in-bounds.

    Proves (for all integers `T >= 2`, `n >= T` with `T | n`):
      1. Write-After-Read freedom: writing token `b1`'s output into slot `b1`
         can never overwrite the unread initial state of any later sequence
         head `b2 > b1` (`T | b2`), stored at `n - n / T + b2 / T`.
      2. Bounds safety: for every `0 <= bb < n`, the source slot
         `n - n / T + bb / T` (if `T | bb`) or `bb - 1` (otherwise) lies in
         `[0, n)`.
    """
    s = z3.Solver()
    n, T, b1, b2 = z3.Ints("n T b1 b2")
    s.add(T >= 2, n >= T, n % T == 0, b1 >= 0, b1 < b2, b2 < n, b2 % T == 0)
    s.add(b1 == n - (n / T) + (b2 / T))
    assert s.check() == z3.unsat

    s2 = z3.Solver()
    n2, T2, bb = z3.Ints("n2 T2 bb")
    s2.add(T2 >= 2, n2 >= T2, n2 % T2 == 0, bb >= 0, bb < n2)
    src_bb = z3.If(bb % T2 == 0, n2 - (n2 / T2) + (bb / T2), bb - 1)
    s2.add(z3.Or(src_bb < 0, src_bb >= n2))
    assert s2.check() == z3.unsat


def test_gdn_chunked_dma_ring_protocol() -> None:
    """Model-check `gdn_in -> gdn_rec_chunked -> rec_drain` DMA ring safety.

    Proves (via exhaustive multi-layer state-machine simulation across 99
    `(B, CB, gdn_bufs)` combinations, including remainder chunks `TR > 0`):
      - No WAW/WAR/RAW race on any ring buffer slot `s in [0, NRB)`.
      - No deadlock or wrong-chunk consumption at `wait_in` / `wait_out`.
      - Zero leaked in-flight DMAs after `rec_drain`, and every chunk `0..NCH-1`
        is written back exactly once per layer.
    """

    def check_schedule(B: int, CB: int, gdn_bufs: int, layers: int = 3) -> list[str]:
        NF, TR = divmod(B, CB)
        NCH = NF + int(TR > 0)
        NRB = min(gdn_bufs, NCH)
        if NCH > 1 and NRB < 2:
            return []
        errs: list[str] = []
        in_sem = [0] * NRB
        out_sem = [0] * NRB
        in_owner: list[tuple[int, int] | None] = [None] * NRB
        out_owner: list[tuple[int, int] | None] = [None] * NRB
        written: dict[int, set[int]] = {o: set() for o in range(layers)}

        def start_in(o: int, j: int, s: int) -> None:
            if out_sem[s] > 0 or in_sem[s] > 0:
                errs.append(f"L{o} j={j}: race on start_in(s={s})")
            in_sem[s] += 1
            in_owner[s] = (o, j)

        def wait_in(o: int, j: int, s: int) -> None:
            if in_sem[s] <= 0 or in_owner[s] != (o, j):
                errs.append(f"L{o} j={j}: deadlock/wrong data on wait_in(s={s})")
                return
            in_sem[s] -= 1

        def start_out(o: int, j: int, s: int) -> None:
            if in_sem[s] > 0 or out_sem[s] > 0:
                errs.append(f"L{o} j={j}: race on start_out(s={s})")
            out_sem[s] += 1
            out_owner[s] = (o, j)

        def wait_out(o: int, j: int, s: int) -> None:
            if out_sem[s] <= 0 or out_owner[s] != (o, j):
                errs.append(f"L{o} j={j}: deadlock/wrong data on wait_out(s={s})")
                return
            out_sem[s] -= 1
            written[o].add(j)

        for o in range(layers):
            if o > 0:
                for j_ in range(NCH - NRB, NCH):
                    wait_out(o - 1, j_, j_ % NRB)
            for s_ in range(NRB):
                start_in(o, s_, s_)
            for j in range(NF):
                s = j % NRB
                wait_in(o, j, s)
                start_out(o, j, s)
                jp, jn = j - 1, j - 1 + NRB
                if j >= 1 and jn < NCH:
                    sp = jp % NRB
                    wait_out(o, jp, sp)
                    start_in(o, jn, sp)
            if TR:
                s = NF % NRB
                wait_in(o, NF, s)
                start_out(o, NF, s)
        for j_ in range(NCH - NRB, NCH):
            wait_out(layers - 1, j_, j_ % NRB)
        if any(in_sem) or any(out_sem):
            errs.append(f"leaked DMAs: in={in_sem}, out={out_sem}")
        for o in range(layers):
            if written[o] != set(range(NCH)):
                errs.append(f"L{o}: missing chunks {set(range(NCH)) - written[o]}")
        return errs

    for CB in (8, 16, 32):
        for B in (4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 72):
            for gdn_bufs in (2, 3, 4):
                assert check_schedule(B, CB, gdn_bufs) == []
