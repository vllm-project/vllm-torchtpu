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
"""Kernel A: the whole post-attention MoE block of a MiniMax-M3 decode layer in one Pallas call per rank.

Per rank (call under shard_map over the 1-D TP mesh of n ranks), for T <= 48 rows:

  1. all-reduce of the o_proj partial (reduce-scatter of n column chunks + all-gather, f32 sum in rank order,
     one bf16 rounding: the bits of kernels/collectives/tp_all_reduce; or, on the rows `hier` covers, the
     two-level protocol of kernels/collectives/tp_all_reduce_hier with its bits; or, with rh, the
     recursive-halving protocol of kernels/collectives/tp_all_reduce_rh, modes bf16 / i8 / i8rs, with its bits);
  2. residual add rounded to bf16 (the new residual) and Gemma RMSNorm in f32 (ir_ops' tpu fused_add_rms_norm);
  3. router: f32 logits, sigmoid, + correction bias, top-k by k passes of row max (ties to the lowest expert id,
     kernels/router_topk._select_values_kernel), weights = picked sigmoid scores renormalized, times
     routed_scale, rounded to bf16 (select_experts with TPU_MOE_TOPK_WEIGHTS_FLOAT32 off);
  4. the shared expert's TP slice: e4m3 per-channel gate_up / down (bf16(x @ bf16(w)) * power-of-two scale) and
     SwiGLU-OAI with clamp, rounded to bf16 after every op as SiluAndMulWithClamp.forward_native;
  5. the routed experts on this rank's 1/n slice of every expert (moe_tp_dense_fp4 packed records): one weight
     stream over the hit experts in ascending id order, dense over the T rows, f32 accumulator (the
     tp_dense_moe_packed body, bd2 option);
  6. bf16(shared + routed) all-reduced like 1. Returns (that sum, the new residual).

The residual, the normed rows, the routing table and the accumulator stay in VMEM. The router and shared-expert
weights are VMEM operands: XLA prefetches them (it placed them in VMEM anyway, and the kernel used to copy them a
second time with a vector copy loop ahead of the first all-reduce). The expert stream starts right after the
router; the hit list goes to SMEM by one DMA under the shared expert, so the expert loop never moves a vector value
to the scalar core.

Scaling at T >= 24 (see vmem_bytes and _expert_tiles): the expert body is bound by MXU result pops, one f32 vreg
per 8 rows x 128 lanes per 128-row quant block, with the rows of a bf16 LHS padded to 16. So 40 rows pop like 48;
the bd2 body's 2 x 40 = 80 rows do not pad, so the kernel picks it by shape (auto_bd2; same bits).

Not bitwise vs the unfused XLA composition (see the tests): the f32 RMSNorm mean, the router and shared-expert
matmuls (MXU accumulation order), sigmoid, the 4-way weight sum and the bf16 activation chain of the shared expert
(XLA may keep excess precision across its bf16 ops). Bitwise: both all-reduces, the residual, the top-k tie rule
and the routed-expert body given the same normed rows and weights.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# A parent kernel (kernels/experimental/mkb) that runs this body next to other stages with their own barrier rounds
# sets BARRIER_OVERRIDE[0] to a dedicated REGULAR semaphore (same scratch address on every rank) while it traces this
# stage: barrier counts are fungible, so stages sharing the call's one barrier semaphore could consume each other's
# signals. None = the call's barrier semaphore (the standalone served call).
BARRIER_OVERRIDE = [None]
# BARRIER_SKIP[0] (set by a parent kernel while it traces this body): False = the entry barrier round as always; True =
# no round; a traced bool = skip it when true (pl.when). The parent must prove every peer has left its previous use of
# this body's remote-written scratch (mkb.ws_period: persistent AR landing buffers / sems, the attention rounds of the
# same layer cover all ranks).
BARRIER_SKIP = [False]
# PRESTAGE[0] (opt-in, set by a parent kernel while it traces this body; wdma only): the router / shared-expert weights
# (and, with qkvn, the next layer's qkv weight) are already in flight into the PARENT's VMEM, started earlier than
# this body's entry (MKB: at layer entry, under the attention stages). {"w": ((gate_v, w1s_v, w2s_v), copies),
# "wq": (wq_v, copy)}: the body uses those refs and only waits the copies (same wait points); its own weight scratch
# is unused (the parent passes small stand-ins). None = the body issues the DMAs itself (wdma_at).
PRESTAGE = [None]


class KaScopes:
    """MKB_KA_SCOPES=1 (profiling only): consecutive named scopes over Kernel A's body (mk_s2x_*; Mosaic trace regions
    under --xla_enable_custom_call_region_trace, read by mkb.tools.mb --prof). Same code otherwise."""

    def __init__(self):
        import os
        self.on, self.cur = os.environ.get("MKB_KA_SCOPES", "") == "1", None

    def enter(self, name):
        self.close()
        if self.on:
            self.cur = jax.named_scope(name)
            self.cur.__enter__()

    def close(self):
        if self.cur is not None:
            self.cur.__exit__(None, None, None)
            self.cur = None


def _barrier_semaphore():
    return BARRIER_OVERRIDE[0] if BARRIER_OVERRIDE[0] is not None else pltpu.get_barrier_semaphore()


from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4.kernel import QB, _act

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
ROW_ALIGN = 8
# Rows of one bf16 vreg (8 sublanes x 2 packed): a bf16 matmul LHS is padded to this many rows.
ROW_PACK = ROW_ALIGN * (4 // jnp.dtype(BF16).itemsize)
# 48 rows covers the c16 decode buckets (4, 8, 24, 40, 48). VMEM (vmem_bytes, MiniMax-M3.1-Flash TP8 shapes, 3
# expert slots): 24.8 MiB at T=32, 25.9 at 40, 26.9 at 48 (bd2: 25.6 / 26.8 / 28.1), of which 9.75 MiB are the
# router / shared-expert weight operands; the scoped limit is the rest + 12 MiB (at least 32 MiB).
MAX_ROWS = 48
_MESH = pl.DeviceIdType.MESH
# tp_all_reduce_hier's layout table rows and peer order (the two-level all-reduce runs in-kernel).
_SIB, _POS, _CORE, _AT = hier_ar.SIB, hier_ar.POS, hier_ar.CORE, hier_ar.AT
_CHIPS, _PEERS = hier_ar._CHIPS, hier_ar._PEERS
# ar2l (flat protocol, same bits): the order a rank sends to its 7 peers, as XOR masks of its mesh index (tpu7x
# id layout, mesh index = 2 * chip + core: ^6 / ^7 the diagonal chip's cores, two ICI hops, first; then the x and y
# neighbours' cores; the sibling, over the on-package link, last). Another layout only reorders the sends.
_AR2L_ORDER = (6, 7, 2, 3, 4, 5, 1)


def _ar2l_split(ar2l, cw):
    """Column parts per flat chunk under ar2l: the largest k <= ar2l with cw / k whole 128-lane tiles."""
    for k in range(max(int(ar2l), 1), 0, -1):
        if cw % k == 0 and (cw // k) % 128 == 0:
            return k
    return 1


# ---- rh: kernels/collectives/tp_all_reduce_rh's recursive-halving protocol in-kernel ------------------------------
# The AR form travels in the `hier` slot of _build as "rh_<mode>[@parts]" (mode bf16 | i8 | i8rs, parts default 2 =
# TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS); its layout table (tp_all_reduce_rh.layout_table) is the tab_ref lead.
RH_MODES = ("bf16", "i8", "i8rs", "i8q1")
RH_DEFAULT_PARTS = 2
# The `hier` tuple of mega_moe() (and LayerGeom.moe_hier / ep_stage hier) also takes the bare "rh": the served RH
# kernel's default form, rh_bf16@RH_DEFAULT_PARTS.
HIER_MODES = ("ag", "full", "rh")


def rh_form(form):
    """'rh_i8@2' -> ('i8', 2); 'rh' -> ('bf16', RH_DEFAULT_PARTS); None for any other form (flat None, hier 'ag' /
    'full')."""
    if form == "rh":
        return "bf16", RH_DEFAULT_PARTS
    if not (isinstance(form, str) and form.startswith("rh_")):
        return None
    base, _, p = form.partition("@")
    mode = base[3:]
    if mode not in RH_MODES:
        raise ValueError(f"rh all-reduce form {form!r}: mode not in {RH_MODES}")
    return mode, int(p) if p else RH_DEFAULT_PARTS


def is_hier(form):
    """The two-level (tp_all_reduce_hier) forms."""
    return bool(form) and rh_form(form) is None


def rh_normalize(form, mp, h, n):
    """The rh form the call runs at mp padded rows: ValueError where the RH layout does not apply (8 ranks, mp a
    multiple of 8, h / 8 lane-aligned chunks); int8 modes on rows that are not a multiple of 64 run bf16, as the
    served tp_all_reduce_rh.all_reduce does."""
    mode, parts = rh_form(form)
    if n != rh_ar._N or not rh_ar.supported(mp, h):
        raise ValueError(f"rh all-reduce: unsupported n={n} [{mp}, {h}]")
    if mode in rh_ar.Q_MODES and not rh_ar.q_supported(mp, mode):
        mode = "bf16"
    return f"rh_{mode}@{parts}"


def _rh_sem_rows(mode):
    """(name, count) per semaphore group of one rh all-reduce, each count x parts DMA semaphores (the served
    kernel's, 1:1)."""
    if mode == "i8q1":  # _call1_q1's: rs / agq (role, int8 | scales), ag_send (7 x 2) flattened
        return (("s1_send", 4), ("s1_recv", 4), ("rs_send", 6), ("rs_recv", 6), ("ag_send", 14),
                ("ag_recv", rh_ar._N), ("agq_recv", 6))
    if mode == "bf16":
        return (("s1_send", 4), ("s1_recv", 4), ("s2_send", 2), ("s2_recv", 2), ("s3_send", 1), ("s3_recv", 1),
                ("ag_send", 7), ("ag_recv", rh_ar._N))
    return (("s1_send", 4), ("s1_recv", 4), ("s2_send", 4), ("s2_recv", 4), ("s3_send", 2), ("s3_recv", 2),
            ("ag_send", 10), ("ag_recv", rh_ar._N), ("agq_recv", 8))


def _rh_nsem(mode, parts):
    return sum(c for _, c in _rh_sem_rows(mode)) * parts


def _rh_scratch(mode, mp, cw):
    """Per rh all-reduce, the buffers beyond the flat protocol's recv [n, mp, cw] / red [mp, cw] (reused)."""
    if mode == "i8q1":  # _call1_q1's buffers (s1_in = recv[0:4]); scale rows per tp_all_reduce_rh._q1_groups
        R, I8 = rh_ar._ROLES, jnp.int8
        _, sp = rh_ar._q1_groups(mp, rh_ar.q1_group_rows())
        return [pltpu.VMEM((R, mp, cw), I8), pltpu.VMEM((R, sp, cw), F32),  # src
                pltpu.VMEM((mp, cw), F32),  # keep
                pltpu.VMEM((R, mp, cw), I8), pltpu.VMEM((R, sp, cw), F32),  # in
                pltpu.VMEM((mp, cw), I8), pltpu.VMEM((sp, cw), F32),  # red
                pltpu.VMEM((R, mp, cw), I8), pltpu.VMEM((R, sp, cw), F32)]  # all-gather slots
    if mode == "bf16":
        return [pltpu.VMEM((5, mp, cw), BF16)]  # s2_keep x2, s3_src, s3_keep, s3_in
    S, I8 = rh_ar.QSCALE_ROWS, jnp.int8
    out = [pltpu.VMEM((2, mp, cw), I8), pltpu.VMEM((2, S, cw), F32),  # s2_src
           pltpu.VMEM((2, mp, cw), F32),  # s2_keep
           pltpu.VMEM((2, mp, cw), I8), pltpu.VMEM((2, S, cw), F32),  # s2_in
           pltpu.VMEM((mp, cw), I8), pltpu.VMEM((S, cw), F32),  # s3_src
           pltpu.VMEM((mp, cw), F32),  # s3_keep
           pltpu.VMEM((mp, cw), I8), pltpu.VMEM((S, cw), F32)]  # s3_in
    if mode == "i8":
        out += [pltpu.VMEM((mp, cw), I8), pltpu.VMEM((S, cw), F32),  # red (int8)
                pltpu.VMEM((4, mp, cw), I8), pltpu.VMEM((4, S, cw), F32)]  # all-gather slots
    else:
        out += [pltpu.VMEM((mp, cw), BF16)]  # red (bf16)
    return out


def _rh_bytes(mode, mp, cw):
    return sum(_nbytes(s.shape, s.dtype) for s in _rh_scratch(mode, mp, cw))


def _rh1q1_all_reduce(src, dst, recv, xs, sems, tab_ref, me, parts, under=None, on_chunk=None, phase="all"):
    """tp_all_reduce_rh._call1_q1 (mode i8q1: the 1hop transport, int8 reduce-scatter round + int8 all-gather, scales
    per TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS rows) on Kernel A's buffers: the same partners (DIAG = P2 of P3,
    tp_all_reduce_rh.onehop_table's row, read from the layout table here), send order, column parts and arithmetic, so
    the served kernel's bits. src [mp, h] VMEM summed over the 8 ranks into dst [mp, h]; returns the sends to wait.
    recv: [8, mp, cw] (s1_in = recv[0:4]); xs: _rh_scratch("i8q1"). No barrier round (the call's entry barrier).
    under: issued once the stage-1 sends are in flight. on_chunk(k): once per chunk k of dst as its final bf16 values
    land (own, the 3 role chunks, then the sibling's 4).
    phase "first": stage 1 only (the sibling's chunks of src, sent; nothing waited); "second": the rest, later,
    with stage 1's sends among those returned (rebuilt, not restarted)."""
    T = rh_ar
    mp, h = src.shape
    w = h // T._N
    parts = T.parts_for(w, parts)
    wp = w // parts
    S, _ = T._q1_groups(mp, T.q1_group_rows())
    base, off = {}, 0
    for name, cnt in _rh_sem_rows("i8q1"):
        base[name] = off
        off += cnt

    def sem(name, i, p):
        return sems.at[(base[name] + i) * parts + p]

    src_q, src_s, keep, in_q, in_s, red_q, red_s, agq, ags = xs
    sib = tab_ref[T.SIB, me]
    p3 = tab_ref[T.P3, me]
    peers = (tab_ref[T.P2, p3], tab_ref[T.P2, me], p3)  # role order D, P2, P3 (D = P2 of P3: onehop_table)
    own = tab_ref[T.OWN, me]
    sends = []

    def col(ref, k, p):
        return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

    def part(ref, p):
        return ref.at[:, pl.ds(p * wp, wp)]

    def sc_part(sref, p):  # the S live scale rows of column part p
        return sref.at[pl.ds(0, S), pl.ds(p * wp, wp)]

    def remote(s_, d_, ssem, rsem, dev, start=True):
        c = pltpu.make_async_remote_copy(s_, d_, ssem, rsem, device_id=(dev,), device_id_type=_MESH)
        if start:
            c.start()
        sends.append(c)

    def wait(ref, s_):
        pltpu.make_async_copy(ref, ref, s_).wait_recv()

    def put_q(v, qref, sref, p):
        q, s_ = T.quantize(v, S)
        part(qref, p)[...] = q
        sc_part(sref, p)[...] = s_

    def get_q(qref, sref, p):
        return T.dequantize(part(qref, p)[...], sc_part(sref, p)[...])

    def send_q(qsrc, ssrc, qdst, sdst, sname, rname, a, p, dev):  # int8 part + its (padded) scale tile
        remote(part(qsrc, p), part(qdst, p), sem(sname, 2 * a, p), sem(rname, 2 * a, p), dev)
        remote(part(ssrc, p), part(sdst, p), sem(sname, 2 * a + 1, p), sem(rname, 2 * a + 1, p), dev)

    def wait_q(qref, sref, rname, a, p):
        wait(part(qref, p), sem(rname, 2 * a, p))
        wait(part(sref, p), sem(rname, 2 * a + 1, p))

    s1_in = lambda j: recv.at[j]  # noqa: E731
    # 1. d2d stage: the sibling's 4 chunks in its order.
    for i in range(4):
        k = tab_ref[T.SIBORDER + i, me]
        for p in range(parts):
            remote(col(src, k, p), part(s1_in(lax.rem(k, 4)), p), sem("s1_send", i, p),
                   sem("s1_recv", lax.rem(k, 4), p), sib, start=phase != "second")
    if phase == "first":
        return sends
    if under is not None:
        under()
    # 2. pairs: the 3 role chunks quantized and sent to their owners, the own pair kept in f32.
    for i in range(4):
        k = tab_ref[T.ORDER + i, me]
        j = lax.rem(k, 4)
        for p in range(parts):
            wait(part(s1_in(j), p), sem("s1_recv", j, p))
            v = (src[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)].astype(F32)
                 + s1_in(j)[:, pl.ds(p * wp, wp)].astype(F32))
            if i < T._ROLES:
                put_q(v, src_q.at[i], src_s.at[i], p)
                send_q(src_q.at[i], src_s.at[i], in_q.at[i], in_s.at[i], "rs_send", "rs_recv", i, p, peers[i])
            else:
                part(keep, p)[...] = v
    # 3. owner reduce (P2, P3, D order), one quantization, int8 all-gather + own bf16 to the sibling.
    for p in range(parts):
        v = keep[:, pl.ds(p * wp, wp)]
        for r in (1, 2, 0):
            wait_q(in_q.at[r], in_s.at[r], "rs_recv", r, p)
            v = v + get_q(in_q.at[r], in_s.at[r], p)
        put_q(v, red_q, red_s, p)
        col(dst, own, p)[...] = get_q(red_q, red_s, p).astype(BF16)
        for a, dev in enumerate(peers):
            send_q(red_q, red_s, agq.at[a], ags.at[a], "ag_send", "agq_recv", a, p, dev)
        remote(col(dst, own, p), col(dst, own, p), sem("ag_send", 6, p), sem("ag_recv", own, p), sib)
    if on_chunk is not None:
        on_chunk(own)
    # 4. the 3 role chunks (dequantized), forwarded in bf16 to the sibling.
    for i in range(T._ROLES):
        k = tab_ref[T.ORDER + i, me]
        for p in range(parts):
            got = col(dst, k, p)
            wait_q(agq.at[i], ags.at[i], "agq_recv", i, p)
            got[...] = get_q(agq.at[i], ags.at[i], p).astype(BF16)
            remote(got, got, sem("ag_send", 8 + 2 * i, p), sem("ag_recv", k, p), sib)
        if on_chunk is not None:
            on_chunk(k)
    # 5. the sibling's half (bf16).
    for i in range(4):
        k = tab_ref[T.SIBORDER + i, me]
        for p in range(parts):
            wait(col(dst, k, p), sem("ag_recv", k, p))
        if on_chunk is not None:
            on_chunk(k)
    return sends


def _rh_all_reduce(src, dst, recv, red, xs, sems, tab_ref, me, mode, parts, under=None, on_chunk=None,
                   phase="all"):
    """tp_all_reduce_rh's protocol on Kernel A's buffers: src [mp, h] (VMEM) summed over the 8 ranks into dst
    [mp, h]; returns the sends to wait. Mode bf16 = the served `_call` (mode bf16), i8 / i8rs = `_call_q` (q_ag /
    not): the same partners (tab_ref = tp_all_reduce_rh.layout_table), send order, column parts and arithmetic, so
    the served kernel's bits. recv / red: the flat protocol's [8, mp, cw] / [mp, cw] buffers (s1_in = recv[0:4];
    bf16 also s2_src = recv[4:6], s2_in = recv[6:8], red = red); xs: _rh_scratch(mode). No barrier round: the call's
    entry barrier covers all ranks, and the two all-reduces of a call use disjoint buffers and semaphores. under:
    issued once the stage-1 (d2d) sends are in flight. on_chunk(k): called once per reduced chunk k of dst as its
    final bf16 values land (the owned chunk once its all-gather sends are issued, then the stage-3 partner's, the
    stage-2 partner's two, the sibling's four), so the qkvn epilogue overlaps the remaining receives."""
    T = rh_ar
    if mode == "i8q1":
        return _rh1q1_all_reduce(src, dst, recv, xs, sems, tab_ref, me, parts, under, on_chunk, phase)
    assert phase == "all", ("rh: stage-1 split in mode i8q1 only", mode)

    def landed(k):
        if on_chunk is not None:
            on_chunk(k)
    mp, h = src.shape
    w = h // T._N
    parts = T.parts_for(w, parts)
    wp = w // parts
    base, off = {}, 0
    for name, cnt in _rh_sem_rows(mode):
        base[name] = off
        off += cnt

    def sem(name, i, p):
        return sems.at[(base[name] + i) * parts + p]

    sib = tab_ref[T.SIB, me]
    p2 = tab_ref[T.P2, me]
    p3 = tab_ref[T.P3, me]
    own = tab_ref[T.OWN, me]
    p3own = tab_ref[T.P3OWN, me]

    def col(ref, k, p):  # chunk k, column part p of an [mp, h] ref
        return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

    def part(ref, p):  # column part p of an [mp, w] ref
        return ref.at[:, pl.ds(p * wp, wp)]

    def remote(src_, dst_, ssem, rsem, dev):
        c = pltpu.make_async_remote_copy(src_, dst_, ssem, rsem, device_id=(dev,), device_id_type=_MESH)
        c.start()
        return c

    def wait(ref, s):
        pltpu.make_async_copy(ref, ref, s).wait_recv()

    def xcol(k, p):  # src chunk k part p as f32
        return src[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)].astype(F32)

    s1_in = lambda j: recv.at[j]  # noqa: E731
    sends = []
    # 1. d2d reduce-scatter: the sibling's 4 chunks in its order.
    for i in range(4):
        k = tab_ref[T.SIBORDER + i, me]
        for p in range(parts):
            sends.append(remote(col(src, k, p), part(s1_in(lax.rem(k, 4)), p), sem("s1_send", i, p),
                                sem("s1_recv", lax.rem(k, 4), p), sib))
    if under is not None:
        under()

    if mode == "bf16":
        x5, = xs
        s2_src = lambda i: recv.at[4 + i]  # noqa: E731
        s2_in = lambda s: recv.at[6 + s]  # noqa: E731
        s2_keep = lambda s: x5.at[s]  # noqa: E731
        s3_src, s3_keep, s3_in = x5.at[2], x5.at[3], x5.at[4]
        for i in range(4):
            k = tab_ref[T.ORDER + i, me]
            j = lax.rem(k, 4)
            for p in range(parts):
                wait(part(s1_in(j), p), sem("s1_recv", j, p))
                v = (xcol(k, p) + s1_in(j)[:, pl.ds(p * wp, wp)].astype(F32)).astype(BF16)
                if i < 2:
                    part(s2_src(i), p)[...] = v
                    sends.append(remote(part(s2_src(i), p), part(s2_in(lax.rem(k, 2)), p), sem("s2_send", i, p),
                                        sem("s2_recv", lax.rem(k, 2), p), p2))
                else:
                    part(s2_keep(lax.rem(k, 2)), p)[...] = v
        for idx, k in enumerate((p3own, own)):
            s = lax.rem(k, 2)
            for p in range(parts):
                wait(part(s2_in(s), p), sem("s2_recv", s, p))
                v = (s2_keep(s)[:, pl.ds(p * wp, wp)].astype(F32)
                     + s2_in(s)[:, pl.ds(p * wp, wp)].astype(F32)).astype(BF16)
                if idx == 0:
                    part(s3_src, p)[...] = v
                    sends.append(remote(part(s3_src, p), part(s3_in, p), sem("s3_send", 0, p),
                                        sem("s3_recv", 0, p), p3))
                else:
                    part(s3_keep, p)[...] = v
        for p in range(parts):
            wait(part(s3_in, p), sem("s3_recv", 0, p))
            v = (s3_keep[:, pl.ds(p * wp, wp)].astype(F32) + s3_in[:, pl.ds(p * wp, wp)].astype(F32)).astype(BF16)
            part(red, p)[...] = v
            col(dst, own, p)[...] = v
            for a, dev in enumerate((p3, p2, sib)):
                sends.append(remote(part(red, p), col(dst, own, p), sem("ag_send", a, p), sem("ag_recv", own, p),
                                    dev))
        landed(own)
        for p in range(parts):
            got = col(dst, p3own, p)
            wait(got, sem("ag_recv", p3own, p))
            sends.append(remote(got, got, sem("ag_send", 3, p), sem("ag_recv", p3own, p), p2))
            sends.append(remote(got, got, sem("ag_send", 4, p), sem("ag_recv", p3own, p), sib))
        landed(p3own)
        for i in range(2):
            k = tab_ref[T.ORDER + i, me]
            for p in range(parts):
                got = col(dst, k, p)
                wait(got, sem("ag_recv", k, p))
                sends.append(remote(got, got, sem("ag_send", 5 + i, p), sem("ag_recv", k, p), sib))
            landed(k)
    else:
        q_ag = mode == "i8"
        (s2_src_q, s2_src_s, s2_keep, s2_in_q, s2_in_s, s3_src_q, s3_src_s, s3_keep, s3_in_q, s3_in_s,
         *rest) = xs
        if q_ag:
            red_q, red_s, agq, ags = rest
        else:
            red8, = rest

        def put_q(v, qref, sref, p):
            q, s = T.quantize(v)
            part(qref, p)[...] = q
            part(sref, p)[...] = s

        def get_q(qref, sref, p):
            return T.dequantize(part(qref, p)[...], part(sref, p)[...])

        for i in range(4):
            k = tab_ref[T.ORDER + i, me]
            j = lax.rem(k, 4)
            for p in range(parts):
                wait(part(s1_in(j), p), sem("s1_recv", j, p))
                v = xcol(k, p) + s1_in(j)[:, pl.ds(p * wp, wp)].astype(F32)
                if i < 2:
                    put_q(v, s2_src_q.at[i], s2_src_s.at[i], p)
                    s = lax.rem(k, 2)
                    sends.append(remote(part(s2_src_q.at[i], p), part(s2_in_q.at[s], p), sem("s2_send", 2 * i, p),
                                        sem("s2_recv", 2 * s, p), p2))
                    sends.append(remote(part(s2_src_s.at[i], p), part(s2_in_s.at[s], p),
                                        sem("s2_send", 2 * i + 1, p), sem("s2_recv", 2 * s + 1, p), p2))
                else:
                    part(s2_keep.at[lax.rem(k, 2)], p)[...] = v
        for idx, k in enumerate((p3own, own)):
            s = lax.rem(k, 2)
            for p in range(parts):
                wait(part(s2_in_q.at[s], p), sem("s2_recv", 2 * s, p))
                wait(part(s2_in_s.at[s], p), sem("s2_recv", 2 * s + 1, p))
                v = s2_keep[s, :, pl.ds(p * wp, wp)] + get_q(s2_in_q.at[s], s2_in_s.at[s], p)
                if idx == 0:
                    put_q(v, s3_src_q, s3_src_s, p)
                    sends.append(remote(part(s3_src_q, p), part(s3_in_q, p), sem("s3_send", 0, p),
                                        sem("s3_recv", 0, p), p3))
                    sends.append(remote(part(s3_src_s, p), part(s3_in_s, p), sem("s3_send", 1, p),
                                        sem("s3_recv", 1, p), p3))
                else:
                    part(s3_keep, p)[...] = v
        for p in range(parts):
            wait(part(s3_in_q, p), sem("s3_recv", 0, p))
            wait(part(s3_in_s, p), sem("s3_recv", 1, p))
            v = s3_keep[:, pl.ds(p * wp, wp)] + get_q(s3_in_q, s3_in_s, p)
            if q_ag:
                put_q(v, red_q, red_s, p)
                col(dst, own, p)[...] = get_q(red_q, red_s, p).astype(BF16)
                slot = lax.rem(own, 4)
                for a, dev in enumerate((p3, p2)):
                    sends.append(remote(part(red_q, p), part(agq.at[slot], p), sem("ag_send", 2 * a, p),
                                        sem("agq_recv", 2 * slot, p), dev))
                    sends.append(remote(part(red_s, p), part(ags.at[slot], p), sem("ag_send", 2 * a + 1, p),
                                        sem("agq_recv", 2 * slot + 1, p), dev))
                sends.append(remote(col(dst, own, p), col(dst, own, p), sem("ag_send", 4, p),
                                    sem("ag_recv", own, p), sib))
            else:
                part(red8, p)[...] = v.astype(BF16)
                col(dst, own, p)[...] = v.astype(BF16)
                for a, dev in enumerate((p3, p2, sib)):
                    sends.append(remote(part(red8, p), col(dst, own, p), sem("ag_send", a, p),
                                        sem("ag_recv", own, p), dev))
        landed(own)
        if q_ag:
            # p3's chunk (int8): into dst, on to p2 (int8) and the sibling (bf16).
            slot = lax.rem(p3own, 4)
            for p in range(parts):
                wait(part(agq.at[slot], p), sem("agq_recv", 2 * slot, p))
                wait(part(ags.at[slot], p), sem("agq_recv", 2 * slot + 1, p))
                got = col(dst, p3own, p)
                got[...] = get_q(agq.at[slot], ags.at[slot], p).astype(BF16)
                sends.append(remote(part(agq.at[slot], p), part(agq.at[slot], p), sem("ag_send", 5, p),
                                    sem("agq_recv", 2 * slot, p), p2))
                sends.append(remote(part(ags.at[slot], p), part(ags.at[slot], p), sem("ag_send", 6, p),
                                    sem("agq_recv", 2 * slot + 1, p), p2))
                sends.append(remote(got, got, sem("ag_send", 7, p), sem("ag_recv", p3own, p), sib))
            landed(p3own)
            for i in range(2):  # p2's owned chunk and its p3's (int8)
                k = tab_ref[T.ORDER + i, me]
                slot = lax.rem(k, 4)
                for p in range(parts):
                    wait(part(agq.at[slot], p), sem("agq_recv", 2 * slot, p))
                    wait(part(ags.at[slot], p), sem("agq_recv", 2 * slot + 1, p))
                    got = col(dst, k, p)
                    got[...] = get_q(agq.at[slot], ags.at[slot], p).astype(BF16)
                    sends.append(remote(got, got, sem("ag_send", 8 + i, p), sem("ag_recv", k, p), sib))
                landed(k)
        else:
            for p in range(parts):
                got = col(dst, p3own, p)
                wait(got, sem("ag_recv", p3own, p))
                sends.append(remote(got, got, sem("ag_send", 3, p), sem("ag_recv", p3own, p), p2))
                sends.append(remote(got, got, sem("ag_send", 4, p), sem("ag_recv", p3own, p), sib))
            landed(p3own)
            for i in range(2):
                k = tab_ref[T.ORDER + i, me]
                for p in range(parts):
                    got = col(dst, k, p)
                    wait(got, sem("ag_recv", k, p))
                    sends.append(remote(got, got, sem("ag_send", 5 + i, p), sem("ag_recv", k, p), sib))
                landed(k)
    for i in range(4):  # the sibling's half (bf16)
        k = tab_ref[T.SIBORDER + i, me]
        for p in range(parts):
            wait(col(dst, k, p), sem("ag_recv", k, p))
        landed(k)
    return sends
# kernels/router_topk.NEG / layers/core/rowmax_topk.NEG
_NEG = -3.0e38
_E4M3_MAX = 448.0
# ar_dup_part / ar_wrong_chunk (ar2l path only): part 0 of every chunk sent in place of the last part; the chunk
# meant for peer t ^ 1 sent to peer t. Both keep the semaphore byte counts, so they show up as wrong sums.
MUTATIONS = ("tie_high", "no_scale", "no_mask", "shared_off", "gcol_stale", "ar_dup_part", "ar_wrong_chunk",
             "qkvn_norm_w")
# qkvn: the next layer's qkv contraction per all-gather chunk in QKV_CN-lane column blocks.
QKV_CN = 768
# Shared-expert matmul blocks: gate_up contracts SHARED_CK rows of H per dot, down writes SHARED_CN columns.
SHARED_CK = 1024
SHARED_CN = 1536
# Rows from which the single-block body is pop-bound (static bundles per expert, deviceless tpu7x compile, 6144 x
# 768 slices: bd2 / single = 1986 / 1920 at 8 rows, 2295 / 2216 at 24, 2747 / 3004 at 40, 3143 / 3034 at 48).
AUTO_BD2_MIN_ROWS = 32
# Timing-only removal arms for the microbench (wrong numbers, never in production): "ar_local" skips both
# all-reduces' remote transfers (each rank reduces only its own partial); "loop_off" keeps the expert DMAs and
# skips the expert compute; "shared_off_t" skips the shared expert compute. Decomposition arms (also timing only):
# "ar1_local" / "ar2_local" one all-reduce local; "stream_off" no expert DMA and no expert loop; "norm_off" no
# residual add / RMSNorm (the AR1 result is the normed rows); "router_off<N>" no router and no hit-list build (the
# hit list is experts 0..N-1, constant routing weights); "empty" barrier only (launch + setup); "wany" the router /
# shared-expert weights as HBM operands (no XLA prefetch; only with "empty"). Probes combine with "+".
# "nobarrier" / "inany" / "outany" (only with "empty"): no barrier; every input / output an HBM ref (no XLA copy to
# or from VMEM around the call).
PROBES = ("ar_local", "loop_off", "shared_off_t", "ar1_local", "ar2_local", "stream_off", "norm_off", "router_off",
          "empty", "wany", "nobarrier", "inany", "outany")


def parse_probe(probe):
    """'a+b+router_off21' -> (frozenset of names, router_off hit count or 0)."""
    if not probe:
        return frozenset(), 0
    names, nfix = set(), 0
    for tok in probe.split("+"):
        if tok.startswith("router_off"):
            nfix = int(tok[len("router_off"):] or 0)
            tok = "router_off"
        if tok not in PROBES:
            raise ValueError(probe)
        names.add(tok)
    if "ar_local" in names:
        names |= {"ar1_local", "ar2_local"}
    return frozenset(names), nfix


def _chunk(total: int, want: int) -> int:
    """The largest divisor of total that is <= want and a multiple of 128 (total itself if none)."""
    for c in range(min(want, total), 127, -128):
        if total % c == 0 and c % 128 == 0:
            return c
    return total


def padded_rows(t: int) -> int:
    return -(-t // ROW_ALIGN) * ROW_ALIGN


def supported(t: int, h: int, n: int) -> bool:
    return 0 < t <= MAX_ROWS and h % (n * 128) == 0 and h % (2 * QB) == 0


def _nbytes(shape, dtype) -> int:
    d = jnp.dtype(dtype)
    bits = 4 if d.name.startswith("float4") else 8 * d.itemsize
    return math.prod(shape) * bits // 8


def vmem_bytes(mp, h, e, n, is2, rows, srows, f2, slots, bd2, gate_dtype=F32, w_dtype=jnp.float4_e2m1fn,
               sw_dtype=jnp.float8_e4m3fn, weights=True, hier=False) -> int:
    """VMEM the call uses: its blocks and scratch, plus the router / shared-expert weight operands unless
    weights=False (XLA allocates and prefetches those outside the kernel's scoped limit)."""
    cw = h // n
    b = 0
    b += 4 * _nbytes((mp, h), BF16)  # 2 inputs, 2 outputs
    b += 2 * (_nbytes((n, mp, cw), BF16) + _nbytes((mp, cw), BF16))  # receive slots, reduced chunks
    b += 3 * _nbytes((mp, h), BF16)  # AR1 result, normed rows, shared + routed
    if weights:
        b += _nbytes((e, h), gate_dtype) + _nbytes((h, is2), sw_dtype) + _nbytes((is2 // 2, h), sw_dtype)
    b += _nbytes((mp, e), F32) + _nbytes((mp, h), F32)  # routing table, accumulator
    b += slots * _nbytes((mp, 128), F32) + _nbytes((1, e), jnp.int32)  # routing-weight columns, hit list
    b += slots * (_nbytes((rows, f2), w_dtype) + _nbytes((srows, f2), F32))
    if bd2:
        b += _nbytes((h // QB // 2, 2 * mp, 2 * QB), BF16) + _nbytes((2 * mp, 2 * QB), BF16)
    if hier:
        b += 2 * _nbytes((4, mp, cw), BF16)  # sibling halves of the two-level all-reduces
    return b


def _expert_tiles(x_of, w, s, nkb, r0, s0, mp, f2, xbd=None, npair=0):
    """sum_kb (x_kb @ w[r0 + kb*QB : +QB]) * s[s0 + kb] as an [mp, f2] f32 sum in kb order (the tp_dense body's
    order, so the same bits). x_of(kb) gives the [mp, QB] LHS block. With xbd (bd2), the first npair pairs of blocks
    go through one 256-row matmul whose block-diagonal LHS xbd(q) is [2 mp, 2 QB]; the other blocks take the
    single path."""
    acc = jnp.zeros((mp, f2), F32)
    kb = 0
    while kb < nkb:
        if xbd is not None and kb // 2 < npair and kb + 1 < nkb:
            rr = jnp.matmul(xbd(kb // 2), w[r0 + kb * QB:r0 + (kb + 2) * QB, :].astype(jnp.float8_e4m3fn),
                            preferred_element_type=F32)
            acc = acc + rr[0:mp] * s[s0 + kb:s0 + kb + 1, :]
            acc = acc + rr[mp:2 * mp] * s[s0 + kb + 1:s0 + kb + 2, :]
            kb += 2
        else:
            blk = jnp.matmul(x_of(kb), w[r0 + kb * QB:r0 + (kb + 1) * QB, :].astype(jnp.float8_e4m3fn),
                             preferred_element_type=F32)
            acc = acc + blk * s[s0 + kb:s0 + kb + 1, :]
            kb += 1
    return acc


def _topk_weights(vals, picks, routed_scale, mutate):
    """Top-k weights: picked sigmoid scores renormalized, times routed_scale, rounded to bf16 (each `vals` entry is
    broadcast against the matching `picks` entry); returns [(pick, weight)]."""
    tot = vals[0]
    for v in vals[1:]:
        tot = tot + v
    tot = jnp.maximum(tot, 1e-20)
    scale = 1.0 if mutate == "no_scale" else routed_scale
    return [(pick, (v / tot * scale).astype(BF16).astype(F32)) for pick, v in zip(picks, vals)]


def _router_rows(logits, bias_ref, mask_ref, e, mp, topk, routed_scale, mutate):
    """Router step 3 on logits [mp, e] (tokens on sublanes): sigmoid, + bias, top-k by k passes of row max (ties to
    the lowest expert id). Returns the routing table g [mp, e] and the per-pick ids / weights columns [mp, 1]."""
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias_ref[...]
    lane = lax.broadcasted_iota(jnp.int32, (mp, e), 1)
    cur = jnp.where(choice > _NEG, choice, _NEG)
    masked = jnp.finfo(F32).min
    picks, vals, idxs = [], [], []
    for _ in range(topk):
        m = jnp.max(cur, axis=1, keepdims=True)
        if mutate == "tie_high":
            idx = jnp.max(jnp.where(cur == m, lane, 0), axis=1, keepdims=True)
        else:
            idx = jnp.min(jnp.where(cur == m, lane, e - 1), axis=1, keepdims=True)
        pick = lane == idx
        idxs.append(idx)
        vals.append(jnp.max(jnp.where(pick, scores, -jnp.inf), axis=1, keepdims=True))
        picks.append(pick)
        cur = jnp.where(pick, masked, cur)
    rowmask = mask_ref[...] if mutate != "no_mask" else jnp.ones((mp, 1), F32)
    g = jnp.zeros((mp, e), F32)
    wks = []
    for pick, w in _topk_weights(vals, picks, routed_scale, mutate):
        w = w * rowmask
        wks.append(w)
        g = jnp.where(pick, w, g)
    return g, idxs, wks


def _router_t(xg, gate_ref, bias_ref, mask_ref, e, mp, topk, routed_scale, form, mutate):
    """_router_rows' table from the transposed layout: experts on sublanes, tokens on lanes, so each top-k pass
    reduces over sublanes (elementwise across vregs, then within one) instead of across lanes. The logits come
    from two dots over the two halves of the experts, which the scheduler can place on the two MXUs; form "t"
    (served) contracts gate_half [e / 2, H] with xg [mp, H] (logits^T directly); form "n" (a reference for the
    tests) contracts xg with gate_half as the original dot does, then one transpose. Each logit is the same
    H-contraction as in _router_rows, and max / min / select are exact in any order, so g is bitwise the same
    wherever the MXU accumulates a logit alike.
    gate_ref: [E, H] VMEM ref (bf16, or cast here). Returns (g [mp, e], per-pick ids and weights as rows [1, mp])."""
    eh = e // 2
    dims = (((1,), (1,)), ((), ()))
    halves = [gate_ref[pl.ds(i * eh, eh), :].astype(BF16) for i in range(2)]
    if form == "t":
        lg_t = jnp.concatenate([lax.dot_general(w, xg, dims, preferred_element_type=F32) for w in halves], axis=0)
    else:
        lg_t = jnp.concatenate([lax.dot_general(xg, w, dims, preferred_element_type=F32) for w in halves], axis=1).T
    sc_t = jax.nn.sigmoid(lg_t)
    ch_t = sc_t + bias_ref[...].T
    sub = lax.broadcasted_iota(jnp.int32, (e, mp), 0)
    cur = jnp.where(ch_t > _NEG, ch_t, _NEG)
    masked = jnp.finfo(F32).min
    picks, vals, idxs = [], [], []
    for _ in range(topk):
        m = jnp.max(cur, axis=0, keepdims=True)
        if mutate == "tie_high":
            idx = jnp.max(jnp.where(cur == m, sub, 0), axis=0, keepdims=True)
        else:
            idx = jnp.min(jnp.where(cur == m, sub, e - 1), axis=0, keepdims=True)
        pick = sub == idx
        idxs.append(idx)
        vals.append(jnp.max(jnp.where(pick, sc_t, -jnp.inf), axis=0, keepdims=True))
        picks.append(pick)
        cur = jnp.where(pick, masked, cur)
    g_t = jnp.zeros((e, mp), F32)
    wts = _topk_weights(vals, picks, routed_scale, mutate)
    for pick, w in wts:
        g_t = jnp.where(pick, w, g_t)
    rowmask = mask_ref[...] if mutate != "no_mask" else jnp.ones((mp, 1), F32)
    rowmask_t = rowmask.T
    # rowmask is 0 / 1 and the weights positive: masking after the selects gives the same bits as before them
    return g_t.T * rowmask, idxs, [w * rowmask_t for _, w in wts]


class _Pair:
    """Two DMAs started / waited as one (gate_borrow's router weight halves)."""

    def __init__(self, a, b):
        self.cps = (a, b)

    def start(self):
        for c in self.cps:
            c.start()

    def wait(self):
        for c in self.cps:
            c.wait()


def _kernel(rank_ref, tab_ref, xa_ref, res_ref, nw_ref, bias_ref, mask_ref, s1_ref, s2_ref, gate_v, w1s_v, w2s_v,
            w_hbm, s_hbm,
            out_ref, resout_ref, *rest,
            n, e, topk, fs, k, nch, slots, eps, routed_scale, gate_ek, router_prec, bd2, debug, mutate,
            act, probe, hier, wsplit=1, wdma=False, ar_shot=0, gate_pre=False, ar2l=None, barrier=True,
            rank_axis=None, wdma_at="entry", qkvn=None, qkvn_eps=1e-6, routed=None, qkvn_late=False,
            gate_borrow=False, ka_scope=frozenset(), qkvn_form="ka", router_t=None, gcol_body=False):
    probe, nfix = parse_probe(probe)
    assert router_t in (None, "t", "n"), router_t
    assert router_t is None or (gate_ek and router_prec != "f32" and not gate_borrow), \
        "router_t: bf16 [E, H] router, no gate_borrow"
    assert not gcol_body or (routed is None and mutate != "gcol_stale"), "gcol_body: the TP-dense stream, no gcol_v"
    # routed knob c (mkb ep_routed): the routed stream's down projections in 2 column passes, the sibling core's half
    # of the output first, whose share of the second all-reduce's d2d first stage then goes out under the second pass
    col_passes = getattr(routed, "col_passes", 1) if routed is not None else 1
    assert col_passes in (1, 2) and (col_passes == 1 or qkvn is not None and not probe), "col passes: 2, qkvn"
    if debug:
        dbg_xn, dbg_g, dbg_sh, dbg_rt = rest[:4]
        rest = rest[4:]
    if routed is None:
        (recv1, red1, y1, recv2, red2, part, xn_v, g_v, gcol_v, acc, wv, sv, hl_v, hit_s, nh_s, *rest) = rest
    else:
        # routed (EP layers, kernels/experimental/mkb/ep_routed): step 5 is routed(ids [mp * topk, 1] i32,
        # weights [mp * topk, 1] f32, xn_v, part); no TP-dense expert stream, so none of its scratch.
        # probes on the shared path only (timing localization of the EP layers' non-routed part)
        assert not bd2 and not debug and probe <= {"ar1_local", "ar2_local", "norm_off", "shared_off_t"}, \
            "routed: no bd2 / debug; probes ar1_local / ar2_local / norm_off / shared_off_t only"
        (recv1, red1, y1, recv2, red2, part, xn_v, g_v, *rest) = rest
    if "y" in ka_scope and qkvn is not None:
        # KA scope y: the second all-reduce's result (qkvn: a scratch) in the normed rows' buffer. xn_v's last reader
        # is the routed step (gather / shared expert); peers write this rank's result only once they hold its
        # second all-reduce contribution, sent after that step.
        out_ref = xn_v
    if bd2:
        xbd, hbd, *rest = rest
    rh = rh_form(hier)
    if rh is not None:
        nrx = len(_rh_scratch(rh[0], 8, 128))
        rhx1, rhx2, rest = rest[:nrx], rest[nrx:2 * nrx], rest[2 * nrx:]
        sib1, sib2 = rhx1, rhx2  # all_reduce's sib_in slot carries the rh buffers
    elif hier:
        sib1, sib2, *rest = rest
    else:
        sib1 = sib2 = None
    shot1 = shot2 = gbf = None
    if gate_pre:
        gbf, *rest = rest
    if ar_shot & 1:
        shot1, *rest = rest
    if ar_shot & 2:
        shot2, *rest = rest
    if wdma:
        # The router / shared-expert weights arrive as HBM operands: fetch them now, under the barrier and the
        # first all-reduce (the HBM stream is idle until the hit list exists), instead of XLA prefetching them
        # into VMEM operands (a copy that shares HBM bandwidth with the previous call's expert stream).
        gate_hbm, w1s_hbm, w2s_hbm = gate_v, w1s_v, w2s_v
        gate_v, w1s_v, w2s_v, *rest = rest
        (ar1_sems, ar2_sems, hsem, esem, wsem) = rest
        if PRESTAGE[0] is not None:  # started by the parent: wait only
            assert not gate_borrow, "gate_borrow: no PRESTAGE"
            (gate_v, w1s_v, w2s_v), wcp = PRESTAGE[0]["w"]
            wdma_at = "pre"
        else:
            wcp = [pltpu.make_async_copy(src, dst, wsem.at[i])
                   for i, (src, dst) in enumerate(((gate_hbm, gate_v), (w1s_hbm, w1s_v), (w2s_hbm, w2s_v)))]
            if gate_borrow:
                # gate_borrow (routed / EP, bf16 router weight [E, H]): its two row halves land in `part` and the
                # output's (second all-reduce result) first E / 2 rows, both dead until the router has run: `part`
                # is first written by the shared expert, and a peer writes this rank's second all-reduce result only
                # once it holds this rank's contribution (sent after the router). Its VMEM scratch is a stand-in.
                eh = gate_hbm.shape[0] // 2
                # KA scope y: out_ref is xn_v's buffer (written by the norm, before the router): the second half
                # lands in part's rows [E / 2, E) when E <= T, else in a phase-A scope buffer (gate_b, _phase_a).
                gate_dst2 = out_ref
                if "y" in ka_scope and qkvn is not None:
                    gate_dst2 = part.at[pl.ds(eh, eh)] if 2 * eh <= xa_ref.shape[0] else None
                if gate_dst2 is None:
                    wcp[0] = None  # built and started in the phase-A scope
                else:
                    wcp[0] = _Pair(pltpu.make_async_copy(gate_hbm.at[pl.ds(0, eh)], part.at[pl.ds(0, eh)],
                                                         wsem.at[0]),
                                   pltpu.make_async_copy(gate_hbm.at[pl.ds(eh, eh)], gate_dst2.at[pl.ds(0, eh)],
                                                         wsem.at[0]))
                    gate_v = (part.at[pl.ds(0, eh)], gate_dst2.at[pl.ds(0, eh)])
        # wdma_at: where the three DMAs start. "entry" ahead of the barrier; "bar" once the barrier round is done;
        # "ar1" once the first all-reduce's first-round sends are in flight (its ICI DMAs queue first). Each is
        # waited right before its first use (router / shared expert), so the bytes ride the HBM-idle barrier + AR1.
        if wdma_at == "entry":
            for c in wcp:
                if c is not None:
                    c.start()
    else:
        (ar1_sems, ar2_sems, hsem, esem) = rest
    if qkvn is not None:
        # The next layer's qkv weight (HBM-pinned operand) into VMEM scratch, under the barrier, the first
        # all-reduce and the router: the expert stream has not started, so the HBM is otherwise idle there.
        nw2_ref, wq_hbm, sq_ref, qkv_out, wq_v, wqsem = qkvn
        if PRESTAGE[0] is not None and "wq" in PRESTAGE[0]:
            wq_v, wq_cp = PRESTAGE[0]["wq"]
            qkvn_late = False
        elif not qkvn_late:
            wq_cp = pltpu.make_async_copy(wq_hbm, wq_v, wqsem.at[0])
            wq_cp.start()
        # qkvn_late: the weight is DMA'd in a scope opened after the routed experts (sharing their freed VMEM), right
        # before the second all-reduce, and waited at the first landed chunk as above (~3 us of DMA under the AR).
    # rank_axis: this rank's mesh index from the device id (lax.axis_index), no scalar-prefetch operand.
    me = rank_ref[0] if rank_axis is None else lax.axis_index(rank_axis)
    mp, h = xa_ref.shape
    _sc = KaScopes()
    cw = h // n
    f2 = 2 * fs

    def chunk(ref, t):
        return ref.at[:, pl.ds(pl.multiple_of(t * cw, cw), cw)]

    def all_reduce(src, recv, red, dst, sems, sib_in, local=False, shot=None, under=None, on_chunk=None,
                   phase="all"):
        """src [mp, h] (a VMEM ref) summed over the n ranks into dst; returns the sends to wait. Flat
        (hier None): tp_all_reduce's protocol, f32 sum in rank order, one rounding. hier "ag" / "full":
        tp_all_reduce_hier's two-level protocol on this layout ([mp, h], chunk = h / 8 columns); every element
        is summed as there (ag: rank order; full: bf16 pair sums of the two cores of a chip, then the 4 pair sums
        in chip order, f32, one rounding), so the bits match the served two-level kernel whatever its layout.
        With shot (an [n, mp, h] VMEM ref, flat only): one round instead of two, every rank sends its whole
        partial to every peer and sums the n partials in rank order in f32 (the reduce-scatter's bits). under: vector
        work with no dependence on the reduction, issued once the first round's sends are in flight. on_chunk(t)
        (flat, hier or rh, not shot / local): called once for each reduced column chunk t of dst as it lands in the
        all-gather (this rank's own chunk first, right after the reduce-scatter; under hier then the 3 chunks from
        the same-index cores, then the sibling's 4; under rh the stage-3 partner's, the stage-2 partner's two, then
        the sibling's 4), so vector work on it overlaps the remaining receives.
        phase (rh i8q1 / hier full): "first" only sends the sibling core's half of src (the d2d first stage; a
        parent may run it as soon as those columns are final, e.g. inside a branch), "second" does the rest later.
        """
        assert on_chunk is None or (shot is None and not local), "on_chunk: flat, hier or rh protocol, no shot / local"
        assert phase == "all" or (not local and shot is None and (rh is not None or hier == "full")), (phase, hier)
        if local:  # timing only: no remote transfer, own partial only
            dst[...] = src[...]
            if under is not None:
                under()
            return []
        if rh is not None:  # tp_all_reduce_rh's protocol (sems: its flat semaphore array; no shot)
            return _rh_all_reduce(src, dst, recv, red, sib_in, sems, tab_ref, me, rh[0], rh[1], under, on_chunk,
                                  phase)
        if hier is None:  # the flat protocol's 4 semaphore rows only (no hier rows allocated)
            rs_send, rs_recv, ag_send, ag_recv = (sems.at[i] for i in range(4))
        else:
            (d2d_send, d2d_recv, rs_send, rs_recv, ag_send, ag_recv, fwd_send, fwd_recv) = (
                sems.at[i] for i in range(8))
        if shot is not None:
            out = []
            for step in range(1, n):
                t = lax.rem(me + step, n)
                c = pltpu.make_async_remote_copy(src, shot.at[me], rs_send.at[step], rs_recv.at[me],
                                                 device_id=(t,), device_id_type=_MESH)
                c.start()
                out.append(c)
            shot[me] = src[...]
            if under is not None:
                under()
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(shot.at[t], shot.at[t], rs_recv.at[t]).wait_recv()
            a = shot[0].astype(F32)
            for s_ in range(1, n):
                a = a + shot[s_].astype(F32)
            dst[...] = a.astype(BF16)
            return out

        def send_all(src_of, target, send_sem, recv_sem):
            out = []
            if ar2l is None:
                for step in range(1, n):
                    t = lax.rem(me + step, n)
                    c = pltpu.make_async_remote_copy(src_of(t), target, send_sem.at[step], recv_sem.at[me],
                                                     device_id=(t,), device_id_type=_MESH)
                    c.start()
                    out.append(c)
                return out
            # ar2l: peers in _AR2L_ORDER (XOR masks of the mesh index: the diagonal chip first, the sibling last),
            # each chunk as `split` column parts (one DMA each, same bytes). The receiver waits per source on the
            # whole chunk, so the parts' bytes add up on one semaphore.
            k = _ar2l_split(ar2l, cw)
            w = cw // k
            for mask in _AR2L_ORDER:
                t = jnp.bitwise_xor(me, mask)
                src_t = src_of(jnp.bitwise_xor(t, 1) if mutate == "ar_wrong_chunk" else t)
                for j in range(k):
                    cols = pl.ds(j * w, w)
                    scols = pl.ds(0, w) if mutate == "ar_dup_part" and j == k - 1 else cols
                    c = pltpu.make_async_remote_copy(src_t.at[:, scols], target.at[:, cols], send_sem.at[mask],
                                                     recv_sem.at[me], device_id=(t,), device_id_type=_MESH)
                    c.start()
                    out.append(c)
            return out

        def recv_all(dst_of, recv_sem):
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(dst_of(t), dst_of(t), recv_sem.at[t]).wait_recv()

        def flat_reduce_scatter(sends):
            sends += send_all(lambda t: chunk(src, t), recv.at[me], rs_send, rs_recv)
            recv[me] = src[:, pl.ds(pl.multiple_of(me * cw, cw), cw)]
            if under is not None:
                under()
            recv_all(lambda t: recv.at[t], rs_recv)
            a = recv[0].astype(F32)
            for s_ in range(1, n):
                a = a + recv[s_].astype(F32)
            red[...] = a.astype(BF16)

        if hier is None:
            sends = []
            flat_reduce_scatter(sends)
            dst[:, pl.ds(pl.multiple_of(me * cw, cw), cw)] = red[...]
            sends += send_all(lambda t: red, chunk(dst, me), ag_send, ag_recv)
            if on_chunk is None:
                recv_all(lambda t: chunk(dst, t), ag_recv)
                return sends
            on_chunk(me)
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(chunk(dst, t), chunk(dst, t), ag_recv.at[t]).wait_recv()
                on_chunk(t)
            return sends

        full = hier == "full"
        sib = tab_ref[_SIB, me]
        pos = tab_ref[_POS, me]
        core = tab_ref[_CORE, me]

        def peer(mask):  # same core index, chip position pos ^ mask
            return tab_ref[_AT + jnp.bitwise_xor(pos, mask), me]

        def owner(i):  # the chunk mesh index i reduces and broadcasts
            return tab_ref[_CORE, i] * _CHIPS + tab_ref[_POS, i] if full else i

        sends = []
        mine = chunk(dst, owner(me))
        if full:
            other = 1 - core
            order = (*_PEERS, 0)
            # 1. d2d reduce-scatter of the column halves, quarter by quarter in the order step 2 sends them.
            for i, mask in enumerate(order):
                t = jnp.bitwise_xor(pos, mask)
                c = pltpu.make_async_remote_copy(chunk(src, other * _CHIPS + t), sib_in.at[t], d2d_send.at[i],
                                                 d2d_recv.at[t], device_id=(sib,), device_id_type=_MESH)
                if phase != "second":  # second: the first phase started it; rebuilt only to be waited
                    c.start()
                sends.append(c)
            if phase == "first":
                return sends
            if under is not None:
                under()
            # 2. ICI reduce-scatter among the same-index cores of each quarter's pair sum (staged in dst: a peer's
            # step-3 chunk lands on the quarter sent to that peer, which the peer has received before it sends).
            for mask in order:
                t = jnp.bitwise_xor(pos, mask)
                got = sib_in.at[t]
                pltpu.make_async_copy(got, got, d2d_recv.at[t]).wait_recv()
                k = core * _CHIPS + t
                pair = (src[:, pl.ds(pl.multiple_of(k * cw, cw), cw)].astype(F32)
                        + sib_in[t].astype(F32)).astype(BF16)
                if mask == 0:
                    recv[pos] = pair
                    continue
                chunk(dst, k)[...] = pair
                c = pltpu.make_async_remote_copy(chunk(dst, k), recv.at[pos], rs_send.at[mask], rs_recv.at[pos],
                                                 device_id=(peer(mask),), device_id_type=_MESH)
                c.start()
                sends.append(c)
            for mask in _PEERS:
                q = jnp.bitwise_xor(pos, mask)
                got = recv.at[q]
                pltpu.make_async_copy(got, got, rs_recv.at[q]).wait_recv()
            a = recv[0].astype(F32)
            for q in range(1, _CHIPS):
                a = a + recv[q].astype(F32)
            red[...] = a.astype(BF16)
        else:
            flat_reduce_scatter(sends)
        mine[...] = red[...]
        if on_chunk is not None:
            on_chunk(owner(me))
        # 3. ICI all-gather of the owned chunk to the same-index cores, and its copy to the sibling.
        for mask in _PEERS:
            c = pltpu.make_async_remote_copy(red, mine, ag_send.at[mask], ag_recv.at[pos],
                                             device_id=(peer(mask),), device_id_type=_MESH)
            c.start()
            sends.append(c)
        c = pltpu.make_async_remote_copy(red, mine, ag_send.at[0], fwd_recv.at[pos], device_id=(sib,),
                                         device_id_type=_MESH)
        c.start()
        sends.append(c)
        # 4. Forward each chunk received in step 3 to the sibling; then wait for the sibling's four.
        for mask in _PEERS:
            q = jnp.bitwise_xor(pos, mask)
            got = chunk(dst, owner(tab_ref[_AT + q, me]))
            pltpu.make_async_copy(got, got, ag_recv.at[q]).wait_recv()
            c = pltpu.make_async_remote_copy(got, got, fwd_send.at[mask], fwd_recv.at[q], device_id=(sib,),
                                             device_id_type=_MESH)
            c.start()
            sends.append(c)
            if on_chunk is not None:  # after the forward is issued: the sibling's copy is not delayed
                on_chunk(owner(tab_ref[_AT + q, me]))
        for q in range(_CHIPS):
            got = chunk(dst, owner(tab_ref[_AT + q, sib]))
            pltpu.make_async_copy(got, got, fwd_recv.at[q]).wait_recv()
            if on_chunk is not None:
                on_chunk(owner(tab_ref[_AT + q, sib]))
        return sends

    # 1. all-reduce of the o_proj partial.
    def gate_cast():
        gbf[...] = gate_v[...].astype(BF16)

    def under1():
        if wdma and wdma_at == "ar1":
            for c in wcp:
                c.start()
        if gate_pre and router_prec != "f32":
            if wdma:
                wcp[0].wait()
            gate_cast()

    def _phase_a(xa_ref, res_ref, recv1, red1, y1, sib1, g_v, gate_v):
        """Steps 0-3 (entry barrier, first all-reduce, residual add + norm, router). Run in place, or (KA scope,
        MKB_KA_SCOPE) inside a pl.run_scoped region holding this phase's buffers. None: the empty probe returned."""
        idxs = wks = g = hitrow = hitlist = None
        _sc.enter("mk_s21_bar")
        if barrier and "nobarrier" not in probe and BARRIER_SKIP[0] is not True:
            bsem = _barrier_semaphore()

            def _round():
                for d in range(n):
                    pl.semaphore_signal(bsem, inc=1, device_id=(d,), device_id_type=_MESH)
                pl.semaphore_wait(bsem, n)
            if BARRIER_SKIP[0] is False:
                _round()
            else:
                pl.when(jnp.logical_not(BARRIER_SKIP[0]))(_round)
        if wdma and wdma_at == "bar":
            for c in wcp:
                c.start()
        if "empty" in probe:
            if probe & {"inany", "outany", "nobarrier"} and probe - {"empty", "inany", "outany", "nobarrier", "wany"}:
                raise ValueError(probe)
            if wdma:
                if wdma_at == "ar1":
                    for c in wcp:
                        c.start()
                for c in wcp:
                    c.wait()
            return None

        _sc.enter("mk_s22_ar1")
        sends = all_reduce(xa_ref, recv1, red1, y1, ar1_sems, sib1, "ar1_local" in probe, shot1,
                           under1 if (gate_pre and router_prec != "f32") or (wdma and wdma_at == "ar1") else None)

        # 2. residual add (rounded) + Gemma RMSNorm in f32.
        _sc.enter("mk_s23_norm")
        if "norm_off" in probe:
            xn = y1[...]
            resout_ref[...] = xn
        else:
            rn = (y1[...].astype(F32) + res_ref[...].astype(F32)).astype(BF16)
            resout_ref[...] = rn
            rf = rn.astype(F32)
            var = jnp.mean(rf * rf, axis=-1, keepdims=True)
            xn = ((rf * lax.rsqrt(var + eps)) * nw_ref[...]).astype(BF16)
        xn_v[...] = xn

        lane0 = lax.broadcasted_iota(jnp.int32, (mp, e), 1)
        if wdma and not (gate_pre and router_prec != "f32"):  # gate_pre waited for it under the first all-reduce
            _sc.enter("mk_s24_gwait")
            wcp[0].wait()
        _sc.enter("mk_s25_router")
        if "router_off" in probe:  # timing only: hit list = experts 0..nfix-1, constant weights
            row0 = lax.broadcasted_iota(jnp.int32, (mp, e), 0)
            g = jnp.where((lane0 < nfix) & (lax.rem(lane0, mp) == row0), 0.25, 0.0).astype(F32)
            g_v[...] = g
            hitrow = jnp.where(lax.broadcasted_iota(jnp.int32, (1, e), 1) < nfix, 1, 0)
            hitlist = lax.broadcasted_iota(jnp.int32, (1, e), 1)
        else:
            # 3. router.
            if router_prec == "f32":
                xg, wg, prec = xn.astype(F32), gate_v[...], lax.Precision.HIGHEST
            else:
                # gate_pre: the bf16 router weight was cast under the first all-reduce's first round (same bits).
                xg, prec = xn, None
                wg = None if gate_borrow or router_t else gbf[...] if gate_pre else gate_v[...].astype(BF16)
            dims = (((1,), (1,)), ((), ())) if gate_ek else (((1,), (0,)), ((), ()))
            if router_t is not None:
                g, idxs, wks = _router_t(xg, gbf if gate_pre else gate_v, bias_ref, mask_ref, e, mp, topk,
                                         routed_scale, router_t, mutate)
            elif gate_borrow:  # the two row halves of the router weight (each logit: the same contraction)
                eh = e // 2
                for i, gh in enumerate(gate_v):
                    g_v[:, i * eh:(i + 1) * eh] = lax.dot_general(xg, gh[...], dims, preferred_element_type=F32)
                logits = g_v[...]
            else:
                logits = lax.dot_general(xg, wg, dims, precision=prec, preferred_element_type=F32)
            if router_t is None:
                g, idxs, wks = _router_rows(logits, bias_ref, mask_ref, e, mp, topk, routed_scale, mutate)
            g_v[...] = g
            if routed is None:
                # Hit experts in ascending id order (moe_tp_dense.tp_dense_routed's stable argsort of the hit mask).
                hitrow = jnp.max(jnp.where(g != 0.0, 1, 0), axis=0, keepdims=True)  # [1, e] int32
                sub_e = lax.broadcasted_iota(jnp.int32, (e, e), 0)
                lane_e = lax.broadcasted_iota(jnp.int32, (e, e), 1)
                cnt_col = jnp.sum(jnp.where(lane_e <= sub_e, hitrow, 0), axis=1, keepdims=True)  # [e, 1] inclusive count
                hitlist = jnp.sum(jnp.where(cnt_col <= lane_e, 1, 0), axis=0, keepdims=True)  # [1, e]: k-th hit expert
                # The whole list to SMEM by one DMA, landing under the shared expert; only the first slots - 1 ids and the
                # count cross from the vector unit to the scalar core directly.
        return sends, xn, idxs, wks, g, hitrow, hitlist

    gate_b = wdma and wcp[0] is None
    if not (ka_scope - {"y"} or gate_b):
        _a = _phase_a(xa_ref, res_ref, recv1, red1, y1, sib1, g_v, gate_v)
    else:
        # MKB_KA_SCOPE (ka_scope, _build): phase A's buffers in one pl.run_scoped region, freed before the routed
        # experts (W0 recipe 1: the call's peak is the max over phases, not the sum). o: the o_proj partial lands in
        # a scope buffer (xa is an HBM operand) and the residual operand lands in resout (the add runs in place);
        # a: AR1's landing buffers (recv1 / red1 / y1, the hier / RH blocks) and the routing table; y with
        # gate_borrow and E > T: the router weight's second half (gate_b). The AR1 sends are waited at the scope's
        # end (their source / landing bytes are freed there). Same arithmetic, same bits.
        assert routed is not None and not debug and wdma and wdma_at == "entry" and "empty" not in probe, \
            "KA scope: routed (EP) Kernel A, wdma at entry, no debug / empty probe"
        shapes = []
        if "o" in ka_scope:
            shapes += [pltpu.VMEM((mp, h), BF16), pltpu.SemaphoreType.DMA((2,))]
        if "a" in ka_scope:
            # peers write recv1 / y1 / the AR1 blocks only after the entry barrier round, which this rank joins
            # inside the scope; a parent that skips the round (BARRIER_SKIP) keeps them persistent instead
            assert barrier and "nobarrier" not in probe and BARRIER_SKIP[0] is False, \
                "KA scope a: needs the call's own entry barrier round"
            sib_shapes = (_rh_scratch(rh[0], mp, cw) if rh is not None else
                          [pltpu.VMEM((_CHIPS, mp, cw), BF16)] if hier else [])
            shapes += [pltpu.VMEM((n, mp, cw), BF16), pltpu.VMEM((mp, cw), BF16), pltpu.VMEM((mp, h), BF16),
                       pltpu.VMEM((mp, e), F32), *sib_shapes]
        if gate_b:
            shapes += [pltpu.VMEM((e // 2, h), gate_hbm.dtype)]

        def _scoped(*bufs):
            it = iter(bufs)
            xa_, res_, rc1, rd1, yy1, sb1, gv, gtv = xa_ref, res_ref, recv1, red1, y1, sib1, g_v, gate_v
            if "o" in ka_scope:
                xa_, osem = next(it), next(it)
                ocp = [pltpu.make_async_copy(xa_ref, xa_, osem.at[0]),
                       pltpu.make_async_copy(res_ref, resout_ref, osem.at[1])]
                for c in ocp:
                    c.start()
                for c in ocp:
                    c.wait()
                res_ = resout_ref
            if "a" in ka_scope:
                rc1, rd1, yy1, gv = next(it), next(it), next(it), next(it)
                sb1 = tuple(next(it) for _ in sib_shapes) if rh is not None else (next(it) if hier else None)
            if gate_b:
                gb = next(it)
                eh = e // 2
                wcp[0] = _Pair(pltpu.make_async_copy(gate_hbm.at[pl.ds(0, eh)], part.at[pl.ds(0, eh)], wsem.at[0]),
                               pltpu.make_async_copy(gate_hbm.at[pl.ds(eh, eh)], gb, wsem.at[0]))
                wcp[0].start()
                gtv = (part.at[pl.ds(0, eh)], gb)
            r = _phase_a(xa_, res_, rc1, rd1, yy1, sb1, gv, gtv)
            for c in r[0]:
                c.wait_send()
            return r[2], r[3]
        _a = pl.run_scoped(_scoped, *shapes)
        _a = ([], None, _a[0], _a[1], None, None, None)
    if _a is None:
        return
    sends, xn, idxs, wks, g, hitrow, hitlist = _a
    if routed is None:
        hl_v[...] = hitlist
        hl_cp = pltpu.make_async_copy(hl_v, hit_s, hsem.at[0])
        hl_cp.start()
        nh_s[0] = 0 if "stream_off" in probe else jnp.sum(hitrow)
        nh = nh_s[0]
        klane = lax.broadcasted_iota(jnp.int32, (1, e), 1)
        elane = lax.broadcasted_iota(jnp.int32, (mp, e), 1)

        rows_w = wv.shape[1]
        wq = rows_w // wsplit

        def copies(slot, ex):
            if wsplit == 1:
                ws = [pltpu.make_async_copy(w_hbm.at[ex], wv.at[slot], esem.at[slot, 0])]
            else:  # wsplit row slices of the record, one descriptor each on the same semaphore
                ws = [pltpu.make_async_copy(w_hbm.at[ex, pl.ds(j * wq, wq)], wv.at[slot, pl.ds(j * wq, wq)],
                                            esem.at[slot, 0]) for j in range(wsplit)]
            return (*ws, pltpu.make_async_copy(s_hbm.at[ex], sv.at[slot], esem.at[slot, 1]))

        def issue(slot, ex):
            for c in copies(slot, ex):
                c.start()
            if gcol_body:  # the column is taken in the expert body (below)
                return
            # The expert's routing-weight column, taken once here (slots - 1 experts ahead of its use, under its
            # weight DMA) instead of a lane select inside the expert body. Stored lane-broadcast.
            col = jnp.sum(jnp.where(elane == ex, g_v[...], 0.0), axis=1, keepdims=True)
            gcol_v[slot] = jnp.broadcast_to(col, (mp, 128))

        for i in range(slots - 1):
            @pl.when(i < nh)
            def _():
                issue(i, jnp.sum(jnp.where(klane == i, hitlist, 0)))

    # 4. shared expert (under the first expert DMAs). routed hooks with takes_shared (mkb ep_layer
    # MKB_EP_OVERLAP) get it as a callable and run it later, under their own weight stream (same bits): piece
    # "all", or "gu" (gate_up + act, a_ parked in part's first Is columns) then "down".
    is2 = w1s_v.shape[1]
    isz = is2 // 2

    def shared(piece="all", xs=None):
        xs = xn_v[...] if xs is None else xs
        if wdma:
            if piece != "down":
                wcp[1].wait()
            if piece != "gu":
                wcp[2].wait()
        if "shared_off_t" in probe:
            if piece != "gu":
                for c0 in range(0, h, _chunk(h, SHARED_CN)):
                    cn = _chunk(h, SHARED_CN)
                    part[:, c0:c0 + cn] = jnp.zeros((mp, cn), BF16)
            return
        if piece == "down":
            a_ = part[:, 0:isz]
        else:
            # Contract in SHARED_CK-row blocks of the e4m3 weight, as the expert body does per QB block, so each
            # block's e4m3 -> MXU conversion stays small and overlaps the next block instead of one [H, 2 Is] pass.
            ck = _chunk(h, SHARED_CK)
            gu = jnp.zeros((mp, is2), F32)
            for c0 in range(0, h, ck):
                gu = gu + jnp.dot(xs[:, c0:c0 + ck], w1s_v[c0:c0 + ck, :], preferred_element_type=F32)
            gu = gu.astype(BF16).astype(F32) * s1_ref[...]
            gu = gu.astype(BF16).astype(F32)
            r = lambda v: v.astype(BF16).astype(F32)  # noqa: E731  one bf16 rounding per torch op
            gate = jnp.minimum(gu[:, :isz], 7.0)
            up = jnp.clip(gu[:, isz:], -7.0, 7.0)
            sg = r(jax.nn.sigmoid(r(1.702 * gate)))
            a_ = r(r(gate * sg) * r(up + 1.0)).astype(BF16)
            if piece == "gu":
                part[:, 0:isz] = a_
                return
        # Down projection in SHARED_CN-lane column blocks (the full contraction per block, so the same bits as
        # one dot), each written to `part` as it lands.
        cn = _chunk(h, SHARED_CN)
        for c0 in range(0, h, cn):
            shc = jnp.dot(a_, w2s_v[:, c0:c0 + cn], preferred_element_type=F32)
            shc = (shc.astype(BF16).astype(F32) * s2_ref[:, c0:c0 + cn]).astype(BF16)
            if mutate == "shared_off":
                shc = jnp.zeros_like(shc)
            part[:, c0:c0 + cn] = shc

    defer_shared = routed is not None and getattr(routed, "takes_shared", False)
    if not defer_shared:
        _sc.enter("mk_s25s_shared")
        shared("all", xn)
    if debug:
        dbg_sh[...] = part[...]

    if routed is not None:
        # 5'. EP routed experts: the routes token-major as [mp * topk, 1] columns (route t * topk + j = pick j of
        # token t, the router_topk_values order), by one-hot bf16 matmuls: ids < 256 and the weights are bf16
        # values, one nonzero product per output, so exact.
        rows = mp * topk
        r_i = lax.broadcasted_iota(jnp.int32, (rows, mp), 0)
        t_i = lax.broadcasted_iota(jnp.int32, (rows, mp), 1)
        tok = r_i // topk
        ids_col = jnp.zeros((rows, 1), F32)
        w_col = jnp.zeros((rows, 1), F32)
        if router_t is not None:  # the picks come as rows [1, mp] (tokens on lanes): one transpose to columns
            id_cols = jnp.concatenate(idxs, axis=0).T
            w_cols = jnp.concatenate(wks, axis=0).T
            idxs = [id_cols[:, j:j + 1] for j in range(topk)]
            wks = [w_cols[:, j:j + 1] for j in range(topk)]
        for j in range(topk):
            sel = ((tok == t_i) & (r_i - tok * topk == j)).astype(BF16)
            ids_col = ids_col + jnp.dot(sel, idxs[j].astype(BF16), preferred_element_type=F32)
            w_col = w_col + jnp.dot(sel, wks[j].astype(BF16), preferred_element_type=F32)
        ids_col = ids_col.astype(jnp.int32)
        _sc.enter("mk_s26_routed")
        rkw = {}
        if col_passes > 1:
            assert rh is not None and rh[0] == "i8q1" or hier == "full", ("col passes: rh i8q1 / hier full", hier)
            # the sibling core's half first: the chunks this rank's first stage sends (rh: its SIBORDER chunks,
            # hier full: the other core's), whichever core this rank is
            rkw["first_block"] = 1 - (tab_ref[rh_ar.OWN, me] // 4 if rh is not None else tab_ref[_CORE, me])
            rkw["on_pass"] = lambda p: all_reduce(part, recv2, red2, out_ref, ar2_sems, sib2, phase="first")
        if defer_shared:
            routed(ids_col, w_col, xn_v, part, shared=shared, **rkw)
        else:
            routed(ids_col, w_col, xn_v, part, **rkw)
    else:
        # 5. routed experts on the TP slices (tp_dense_moe_packed body, column-tiled).
        acc[...] = jnp.zeros_like(acc)
        if bd2:
            xbd[...] = jnp.zeros_like(xbd)
            hbd[...] = jnp.zeros_like(hbd)
            for q in range(k // QB // 2):
                for i in range(2):
                    c0 = (2 * q + i) * QB
                    xbd[q, i * mp:(i + 1) * mp, i * QB:(i + 1) * QB] = xn[:, c0:c0 + QB]
        hl_cp.wait()
        nkb = fs // QB

        def body(t, slot):
            # slot = t % slots, carried (a scalar divide per use was on the loop head's critical path).
            ahead = jnp.where(slot == 0, slots - 1, slot - 1)  # (t + slots - 1) % slots

            @pl.when(t + slots - 1 < nh)
            def _():
                issue(ahead, hit_s[0, t + slots - 1])
            for c in copies(slot, hit_s[0, t]):
                c.wait()
            nxt = jnp.where(slot == slots - 1, 0, slot + 1)
            if "loop_off" in probe:
                return nxt
            w = wv.at[slot]
            s = sv.at[slot]
            if gcol_body:
                # the routing-weight column in the body's own block, where its cross-lane sum runs beside the
                # gate_up pushes; issue() under the loop's pl.when then only starts DMAs (same values)
                gcol = jnp.sum(jnp.where(elane == hit_s[0, t], g_v[...], 0.0), axis=1, keepdims=True)
            gg = _expert_tiles(lambda kb: xn_v[:, kb * QB:(kb + 1) * QB], w, s, k // QB, 0, 0, mp, f2,
                               (lambda q: xbd[q]) if bd2 else None, k // QB // 2)
            hh = _act(gg, fs, act)
            if not gcol_body:
                gcol = gcol_v[nxt if mutate == "gcol_stale" else slot][:, 0:1]
            hh = (hh * gcol).astype(BF16)
            if bd2:
                hbd[0:mp, 0:QB] = hh[:, 0:QB]
                hbd[mp:2 * mp, QB:2 * QB] = hh[:, QB:2 * QB]
            for j in range(nch):
                pp = _expert_tiles(lambda kb: hh[:, kb * QB:(kb + 1) * QB], w, s, nkb, k + j * fs, k // QB + j * nkb,
                                   mp, f2, (lambda q: hbd[...]) if bd2 else None, 1)
                acc[:, j * f2:(j + 1) * f2] += pp
            return nxt

        lax.fori_loop(0, nh, body, jnp.int32(0))
        routed = acc[...].astype(BF16)
        part[...] = (part[...].astype(F32) + routed.astype(F32)).astype(BF16)
        if debug:
            dbg_xn[...] = xn
            dbg_g[...] = g
            dbg_rt[...] = routed

    # 6. all-reduce of shared + routed into the output.
    _sc.enter("mk_s27_ar2")
    if qkvn is None:
        sends += all_reduce(part, recv2, red2, out_ref, ar2_sems, sib2, "ar2_local" in probe, shot2)
        _sc.enter("mk_s29_drain")
        for c in sends:
            c.wait_send()
        _sc.close()
        return
    # qkvn: the next layer's input (residual add + Gemma RMSNorm) and its qkv projection, chunk by chunk as the
    # second all-reduce's all-gather lands (out_ref is a VMEM scratch here). Per row, RMSNorm's rsqrt is a scalar
    # factor, so it is applied after the contraction: qkv = bf16(sum_t bf16(r_t * w_t) @ wq_t * rsqrt(mean(r^2) +
    # eps)) * s, with r = bf16(moe + residual) the next residual (bitwise, the served bf16 add).
    def _qkvn_served(wq_v, wq_cp):
        # qkvn_form "split_bf16" / "widen" (QKVN_FORMS): the served decode path of the next layer's input instead of
        # Kernel A's (c48 / c56: GemmaRMSNorm, ir_ops fused_add_rms_norm / quant.add_norm_deferred, then qkv_proj by
        # FP8_SPLIT_BF16 at T <= FP8_SPLIT_MAX_ROWS, else e4m3_dot.widen_norm_matmul): r = bf16(moe + residual) as
        # the all-gather lands; after it, per row x = bf16(r * rsqrt(mean(r^2) + eps) * w) (f32), into the second
        # all-reduce's buffer (dead by then); then the split-e4m3 matmul (exact power-of-two row scale) or the
        # widening kernel's column blocks (e4m3_dot._widen_kernel: dot rounded to bf16, times the bf16 scale).
        nq = wq_v.shape[1]
        sends_ = list(sends)

        def on_chunk(t):
            cols = pl.ds(pl.multiple_of(t * cw, cw), cw)
            resout_ref[:, cols] = (out_ref[:, cols].astype(F32) + resout_ref[:, cols].astype(F32)).astype(BF16)

        sends_ += all_reduce(part, recv2, red2, out_ref, ar2_sems, sib2, False, None, None, on_chunk)
        # The normed rows go into the all-reduce's result buffer, which the protocol's forwarding sends (hier / rh)
        # may still read: drain this rank's sends first.
        _sc.enter("mk_s29_drain")
        for c in sends_:
            c.wait_send()
        _sc.enter("mk_s28_qkvout")
        nr = QKVN_NORM_ROWS if mp % QKVN_NORM_ROWS == 0 else mp
        for r0 in range(0, mp, nr):
            rows = pl.ds(r0, nr)
            rf = resout_ref[rows, :].astype(F32)
            var = jnp.mean(rf * rf, axis=-1, keepdims=True)
            out_ref[rows, :] = ((rf * lax.rsqrt(var + qkvn_eps)) * nw2_ref[...]).astype(BF16)
        wq_cp.wait()
        sq = sq_ref[...]
        if qkvn_form == "split_bf16":
            from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
            qkv_out[...] = oproj_stage.oproj_split(out_ref[...], wq_v, sq, scale="pow2")
        else:
            cols_n = min(QKVN_WIDEN_COLS, nq)
            for c0 in range(0, nq, cols_n):
                blk = pl.ds(c0, cols_n)
                y = jnp.dot(out_ref[...], wq_v[:, blk].astype(BF16), preferred_element_type=F32)
                qkv_out[:, blk] = y.astype(BF16) * sq[:, c0:c0 + cols_n].astype(BF16)
        _sc.close()

    def _qkvn_tail(wq_v, wq_cp, wq_rows=None):
        """wq_rows(t) (col passes): the DMA of the qkv weight rows column chunk t contracts with, waited before
        that chunk's contraction (else the whole weight's wq_cp before the first)."""
        if qkvn_form != "ka":
            return _qkvn_served(wq_v, wq_cp)
        nq = wq_v.shape[1]
        cn = _chunk(nq, QKV_CN)
        st = {"ss": jnp.zeros((mp, 1), F32), "acc": [jnp.zeros((mp, cn), F32) for _ in range(nq // cn)],
              "waited": False}
        sends_ = list(sends)

        def on_chunk(t):
            if wq_rows is not None:
                _sc.enter("mk_s27w_wqwait")
                wq_rows(t).wait()
                _sc.enter("mk_s27_ar2")
            elif not st["waited"]:
                _sc.enter("mk_s27w_wqwait")
                wq_cp.wait()
                _sc.enter("mk_s27_ar2")
                st["waited"] = True
            cols = pl.ds(pl.multiple_of(t * cw, cw), cw)
            r = (out_ref[:, cols].astype(F32) + resout_ref[:, cols].astype(F32)).astype(BF16)
            resout_ref[:, cols] = r
            rf = r.astype(F32)
            st["ss"] = st["ss"] + jnp.sum(rf * rf, axis=1, keepdims=True)
            xs = (rf * nw2_ref[:, cols]).astype(BF16)
            if mutate == "qkvn_norm_w":
                xs = rf.astype(BF16)
            for j in range(nq // cn):
                st["acc"][j] = st["acc"][j] + jnp.dot(xs, wq_v[cols, pl.ds(j * cn, cn)],
                                                      preferred_element_type=F32)

        sends_ += all_reduce(part, recv2, red2, out_ref, ar2_sems, sib2, False, None, None, on_chunk,
                             phase="second" if col_passes > 1 else "all")
        _sc.enter("mk_s28_qkvout")
        rs = lax.rsqrt(st["ss"] * (1.0 / h) + qkvn_eps)
        for j in range(nq // cn):
            q = (st["acc"][j] * rs).astype(BF16).astype(F32) * sq_ref[:, j * cn:(j + 1) * cn]
            qkv_out[:, j * cn:(j + 1) * cn] = q.astype(BF16)
        _sc.enter("mk_s29_drain")
        for c in sends_:
            c.wait_send()
        _sc.close()


    if qkvn_late and col_passes > 1:
        # The second all-reduce's tail is shorter with col passes: the weight by column chunk's rows, this rank's
        # own chunk (on_chunk's first) first, so the first contraction waits for 1 / n of it.
        _sc.close()

        def late_rows(wq_buf, sem):
            def piece(t):
                rows = pl.ds(pl.multiple_of(t * cw, cw), cw)
                return pltpu.make_async_copy(wq_hbm.at[rows], wq_buf.at[rows], sem.at[t])
            own = tab_ref[rh_ar.OWN, me] if rh is not None else tab_ref[_CORE, me] * _CHIPS + tab_ref[_POS, me]
            for i in range(n):
                piece(lax.rem(own + i, n)).start()
            _sc.enter("mk_s27_ar2")
            _qkvn_tail(wq_buf, None, piece)
        pl.run_scoped(late_rows, pltpu.VMEM(tuple(wq_hbm.shape), wq_hbm.dtype), pltpu.SemaphoreType.DMA((n,)))
    elif qkvn_late:
        _sc.close()

        def late(wq_buf, sem):
            cp = pltpu.make_async_copy(wq_hbm, wq_buf, sem.at[0])
            cp.start()
            _sc.enter("mk_s27_ar2")
            _qkvn_tail(wq_buf, cp)
        pl.run_scoped(late, pltpu.VMEM(tuple(wq_hbm.shape), wq_hbm.dtype), pltpu.SemaphoreType.DMA((1,)))
    else:
        _qkvn_tail(wq_v, wq_cp)


def _scalars(kern, has_rank, has_tab, *refs, **kw):
    """The kernel with only the scalar-prefetch operands the call has: no layout table with hier off (tab_ref is
    never read on the flat path), no rank operand with rank_axis (the rank comes from the device id)."""
    rank_ref = refs[0] if has_rank else None
    tab_ref = refs[int(has_rank)] if has_tab else None
    return kern(rank_ref, tab_ref, *refs[int(has_rank) + int(has_tab):], **kw)


_N_OPS = 12  # operands per layer after the scalar prefetch
# qkvn forms (_build qkvn_form): "ka" Kernel A's own (norm factor after the contraction); "split_bf16" / "widen" the
# served c48 / c56 decode qkv paths (FP8_SPLIT_BF16 at T <= FP8_SPLIT_MAX_ROWS / FP8_WIDEN_LINEARS qkv_proj above).
QKVN_FORMS = ("ka", "split_bf16", "widen")
QKVN_NORM_ROWS = 32  # e4m3_dot._NORM_ROWS
QKVN_WIDEN_COLS = 256  # e4m3_dot._WIDEN_COLS


@dataclasses.dataclass(frozen=True)
class StageParts:
    """A kernel body with its call geometry, for running it inside another kernel. kern takes
    (rank_ref, tab_ref, *operands, *outputs, *scratch); in_specs / out_specs give each operand's / output's memory
    space (VMEM: the parent stages it in VMEM; HBM: the parent passes an HBM ref)."""
    kern: object
    outs: tuple
    in_specs: tuple
    out_specs: tuple
    scratch: tuple
    vmem_used: int
    collective_id: int


def _kernel_x2(rank_ref, tab_ref, *refs, x2w=False, **kw):
    """x2 (timing probe, M1): two consecutive MoE tails in one call, with no attention between them. Layer 2's
    o_proj partial and residual operands get + bf16(layer-1 output * 1e-30) first (the microbench chain's glue),
    so its first all-reduce cannot start before layer 1 has finished. One barrier per call: layer 2 skips it, as
    its first all-reduce only writes buffers (recv1 / y1, the AR1 semaphores) every peer finished reading in
    layer 1 before it sent anything for layer 2, and the two all-reduces of a layer use disjoint buffers.
    x2w: layer 2's router / shared-expert weights are HBM operands DMA'd into VMEM scratch at entry, under layer 1
    (no XLA prefetch of two layers' weights)."""
    a, b = refs[:_N_OPS], list(refs[_N_OPS:2 * _N_OPS])
    out_ref, resout_ref = refs[2 * _N_OPS:2 * _N_OPS + 2]
    mid_out, mid_res, xa2v, res2v, *scr = refs[2 * _N_OPS + 2:]
    if x2w:
        g2, w12, w22, wsem2, *scr = scr
        wcp = [pltpu.make_async_copy(b[7 + i], dst, wsem2.at[i]) for i, dst in enumerate((g2, w12, w22))]
        for c in wcp:
            c.start()
        b[7:10] = [g2, w12, w22]
    _kernel(rank_ref, tab_ref, *a, mid_out, mid_res, *scr, **kw)
    if x2w:
        for c in wcp:
            c.wait()
    d = mid_out[...] * jnp.asarray(1e-30, BF16)
    xa2v[...] = b[0][...] + d
    res2v[...] = b[1][...] + d
    _kernel(rank_ref, tab_ref, xa2v, res2v, *b[2:], out_ref, resout_ref, *scr, barrier=False, **kw)


def _kernel_qkvn(rank_ref, tab_ref, *refs, **kw):
    """qkvn: the 12 operands, then the next layer's (norm weight, qkv weight in HBM, qkv scale); outputs (next
    qkv, next residual); the second all-reduce's result, the qkv weight and its DMA semaphore lead the scratch."""
    ins, (nw2, wq_hbm, sq), (qkv_out, resout) = refs[:_N_OPS], refs[_N_OPS:_N_OPS + 3], refs[_N_OPS + 3:_N_OPS + 5]
    y2, wq_v, wqsem, *scr = refs[_N_OPS + 5:]
    _kernel(rank_ref, tab_ref, *ins, y2, resout, *scr, qkvn=(nw2, wq_hbm, sq, qkv_out, wq_v, wqsem), **kw)


def _shared_rows(kern, npre, stacked, offset, is2, h):
    """layer kernel for shared_stacked (and tw / ts stacked): the call's last scalar-prefetch operand is the layer;
    the shared-expert weights sh_w1 / sh_w2 ([L, H, 2 Is] / [L, Is, H], HBM, wdma) are read at row layer + offset in
    place, their f32 scales sh_s1 / sh_s2 ([L, 2 Is] / [L, H], HBM) have that row DMA'd into VMEM ([1, ...]) before
    the body runs; tw / ts (stacked) at row layer. One layer scalar, the body's operands as without stacks."""

    def wrapped(*refs, **kw):
        pre, layer = refs[:npre], refs[npre][0]
        rest = list(refs[npre + 1:])
        row = layer + offset
        s1h, s2h = rest[5], rest[6]
        rest[8], rest[9] = rest[8].at[row], rest[9].at[row]
        if stacked:
            rest[10], rest[11] = rest[10].at[layer], rest[11].at[layer]

        def body(s1v, s2v, sem):
            c1 = pltpu.make_async_copy(s1h.at[pl.ds(row, 1)], s1v, sem.at[0])
            c2 = pltpu.make_async_copy(s2h.at[pl.ds(row, 1)], s2v, sem.at[1])
            c1.start(); c2.start(); c1.wait(); c2.wait()
            rest[5], rest[6] = s1v, s2v
            kern(*pre, *rest, **kw)
        pl.run_scoped(body, pltpu.VMEM((1, is2), F32), pltpu.VMEM((1, h), F32), pltpu.SemaphoreType.DMA((2,)))

    return wrapped


def _ka_scope_standins(scratch, used, ka_scope, qkvn, mp, h, rh, hier, n):
    """_build's scratch with the ka_scope buffers as small stand-ins (positions kept), and the call-lifetime bytes
    without them (the phase-A ones sit under the routed step's scope)."""
    scratch = list(scratch)
    at = 3 if qkvn else 0  # qkvn: y2, the qkv weight and its semaphore lead the scratch
    small = lambda x: pltpu.VMEM((1,) * (len(x.shape) - 2) + (8, 128), x.dtype)  # noqa: E731
    idx = []
    if "y" in ka_scope and qkvn:
        idx.append(0)
    if "a" in ka_scope:
        idx += [at, at + 1, at + 2, at + 7]  # recv1, red1, y1, routing table
        blk = at + 8  # the hier / RH blocks after the 8 shared entries (routed: no TP-dense stream scratch)
        if rh is not None:
            idx += list(range(blk, blk + len(_rh_scratch(rh[0], mp, h // n))))  # AR1's (AR2's follow)
        elif hier:
            idx.append(blk)
    for i in idx:
        used -= _nbytes(scratch[i].shape, scratch[i].dtype)
        scratch[i] = small(scratch[i])
    return scratch, used


@functools.cache
def _build(n, mp, h, e, topk, is2, rows, srows, f2, slots, eps, routed_scale, gate_ek, router_prec, bd2, debug,
           mutate, act, gate_dtype, w_dtype, sw_dtype, interpret, probe=None, hier=None, wsplit=1, wdma=False,
           ar_shot=0, gate_pre=False, ar2l=None, layers=1, rank_axis=None, copts=frozenset(), x2w=False,
           wdma_at="entry", nq=0, qkvn_eps=1e-6, parts=False, stacked=False, routed=None, shared_stacked=False,
           shared_offset=0, qkvn_late=False, gate_borrow=False, ka_scope=frozenset(), qkvn_form="ka", router_t=None,
           gcol_body=False):
    """The Kernel A pallas_call; parts=True returns its pieces instead (StageParts) so a parent kernel (the decode
    megakernel, kernels/experimental/mkb) can run the same body on the same scratch under pl.run_scoped.
    stacked: tw / ts are [L, ...] stacks and the call takes the layer as its LAST scalar-prefetch operand; the body
    sees tw.at[layer] / ts.at[layer] (kernels/stacked.layer_kernel), the arithmetic is unchanged.
    routed (parts only): a callable that replaces step 5 (EP layers; see _kernel): the TP-dense expert operands
    (tw, ts) are passed as None and their scratch is not allocated.
    ka_scope (parts + routed only; mkb.ep_layer MKB_KA_SCOPE): Kernel A's VMEM phase layout, same bits. "o" the o_proj
    partial and residual operands in HBM (the partial lands in a phase-A scope buffer, the residual in the residual
    output); "a" the first all-reduce's landing buffers and the routing table in the phase-A scope (needs the call's
    own entry barrier); "y" (qkvn) the second all-reduce's result in the normed rows' buffer. Their call-lifetime
    scratch entries become stand-ins (same scratch order: mkb.ws_period indexes it)."""
    ka_scope = frozenset(ka_scope)
    assert not ka_scope - {"o", "a", "y"}, ka_scope
    assert not ka_scope or (routed is not None and wdma and wdma_at == "entry"), "ka_scope: routed, wdma at entry"
    assert routed is None or (parts and not bd2 and not debug and layers == 1), "routed: parts, no bd2 / debug"
    # gate_borrow: the router weight's VMEM is `part` + the output's first rows (_kernel); no scratch of its own
    assert not gate_borrow or (routed is not None and wdma and gate_ek and not gate_pre and router_prec == "bf16"
                               and jnp.dtype(gate_dtype) == jnp.dtype(BF16) and e % 2 == 0 and e // 2 <= mp
                               and not (layers == 2 and x2w)), "gate_borrow: routed + wdma, bf16 [E, H] gate, E <= 2 T"
    fs = f2 // 2
    assert layers in (1, 2) and not (layers == 2 and (debug or wdma)), (layers, debug, wdma)
    qkvn = nq > 0
    rh = rh_form(hier)
    if rh is not None:
        assert ar_shot == 0, "rh all-reduce: no ar_shot"
        assert n == rh_ar._N and rh_ar.supported(mp, h), ("rh all-reduce layout", n, mp, h)
        assert rh[0] not in rh_ar.Q_MODES or rh_ar.q_supported(mp, rh[0]), ("rh int8 mode: rows % 64 (rh_normalize)", mp)
    assert not qkvn or (layers == 1 and not debug and not ar_shot & 2 and ar2l is None
                        and not parse_probe(probe)[0]), "qkvn: one layer, no one-shot second all-reduce, no probe"
    k = h
    nch = (rows - k) // fs
    assert nch * f2 == h, (rows, k, fs, h)
    cw = h // n
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kern = functools.partial(
        _kernel if layers == 1 else _kernel_x2, n=n, e=e, topk=topk, fs=fs, k=k, nch=nch, slots=slots, eps=eps, routed_scale=routed_scale,
        gate_ek=gate_ek, router_prec=router_prec, bd2=bd2, debug=debug, mutate=mutate, act=act, probe=probe,
        hier=hier, wsplit=wsplit, wdma=wdma, ar_shot=ar_shot, gate_pre=gate_pre, ar2l=ar2l, rank_axis=rank_axis,
        wdma_at=wdma_at,
        **({"x2w": x2w} if layers == 2 else {}), **({"qkvn_eps": qkvn_eps, "qkvn_late": bool(qkvn_late)} if qkvn else {}),
        **({"routed": routed} if routed is not None else {}), **({"gate_borrow": True} if gate_borrow else {}),
        **({"ka_scope": ka_scope} if ka_scope else {}),
        **({"qkvn_form": qkvn_form} if qkvn_form != "ka" else {}),
        **({"router_t": router_t} if router_t else {}), **({"gcol_body": True} if gcol_body else {}))
    assert qkvn_form in QKVN_FORMS and (qkvn_form == "ka" or qkvn), qkvn_form
    if qkvn:
        kern = functools.partial(_kernel_qkvn, **kern.keywords)
    outs = [jax.ShapeDtypeStruct((mp, nq) if qkvn else (mp, h), BF16), jax.ShapeDtypeStruct((mp, h), BF16)]
    if debug:
        outs += [jax.ShapeDtypeStruct((mp, h), BF16), jax.ShapeDtypeStruct((mp, e), F32),
                 jax.ShapeDtypeStruct((mp, h), BF16), jax.ShapeDtypeStruct((mp, h), BF16)]
    # x2: layer 1's (out, residual) and layer 2's glued (o_proj partial, residual), ahead of the shared scratch.
    scratch = [pltpu.VMEM((mp, h), BF16)] * (4 if layers == 2 else 0)
    if qkvn:  # second all-reduce result, next layer's qkv weight, its DMA semaphore (_kernel_qkvn)
        # qkvn_late: the weight's VMEM is a scope after the routed step (a minimal stand-in here keeps the order)
        scratch += [pltpu.VMEM((mp, h), BF16), pltpu.VMEM((32, 128) if qkvn_late else (h, nq), jnp.float8_e4m3fn),
                    pltpu.SemaphoreType.DMA((1,))]
    if layers == 2 and x2w:
        scratch += [pltpu.VMEM((e, h) if gate_ek else (h, e), gate_dtype), pltpu.VMEM((h, is2), sw_dtype),
                    pltpu.VMEM((is2 // 2, h), sw_dtype), pltpu.SemaphoreType.DMA((3,))]
    scratch += [
        pltpu.VMEM((n, mp, cw), BF16), pltpu.VMEM((mp, cw), BF16), pltpu.VMEM((mp, h), BF16),  # AR1
        pltpu.VMEM((n, mp, cw), BF16), pltpu.VMEM((mp, cw), BF16), pltpu.VMEM((mp, h), BF16),  # AR2 (+ src)
        pltpu.VMEM((mp, h), BF16),  # normed rows
        pltpu.VMEM((mp, e), F32),  # routing table
    ]
    if routed is None:  # the TP-dense expert stream's
        scratch += [
            pltpu.VMEM((slots, mp, 128), F32),  # routing-weight column per expert slot (lane-broadcast)
            pltpu.VMEM((mp, h), F32),  # routed accumulator
            pltpu.VMEM((slots, rows, f2), w_dtype),
            pltpu.VMEM((slots, srows, f2), F32),
            pltpu.VMEM((1, e), jnp.int32),  # hit list, staged for the SMEM DMA
            pltpu.SMEM((1, e), jnp.int32),
            pltpu.SMEM((1,), jnp.int32),
        ]
    if bd2:
        scratch += [pltpu.VMEM((k // QB // 2, 2 * mp, 2 * QB), BF16), pltpu.VMEM((2 * mp, 2 * QB), BF16)]
    if rh is not None:
        scratch += _rh_scratch(rh[0], mp, cw) * 2  # AR1's, AR2's
    elif hier:
        scratch += [pltpu.VMEM((_CHIPS, mp, cw), BF16), pltpu.VMEM((_CHIPS, mp, cw), BF16)]  # sibling halves
    if gate_pre:
        scratch += [pltpu.VMEM((e, h) if gate_ek else (h, e), BF16)]
    scratch += [pltpu.VMEM((n, mp, h), BF16)] * ((ar_shot & 1) + (ar_shot >> 1 & 1))
    if wdma:
        scratch += [pltpu.VMEM((8, 128) if gate_borrow else (e, h) if gate_ek else (h, e), gate_dtype),
                    pltpu.VMEM((h, is2), sw_dtype), pltpu.VMEM((is2 // 2, h), sw_dtype)]
    nsem = 8 if hier else 4  # the two-level protocol's rows only when it can run
    arsem = (pltpu.SemaphoreType.DMA((_rh_nsem(*rh),)) if rh is not None  # rh: its own flat semaphore array
             else pltpu.SemaphoreType.DMA((nsem, n)))
    scratch += [arsem, arsem, pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((slots, 2))]
    if wdma:
        scratch += [pltpu.SemaphoreType.DMA((3,))]
    # The scoped limit covers blocks and scratch only: a limit that also counted the 9.75 MiB of weight operands
    # left XLA no room to prefetch the next layer's weights under this call (chain HLO: serialized copies).
    used = vmem_bytes(mp, h, e, n, is2, rows, srows, f2, slots, bd2, gate_dtype, w_dtype, sw_dtype, weights=wdma,
                      hier=is_hier(hier))
    if rh is not None:
        used += 2 * _rh_bytes(rh[0], mp, cw)
    if gate_borrow:
        used -= _nbytes((e, h), gate_dtype)
    if routed is not None:
        used -= (_nbytes((slots, mp, 128), F32) + _nbytes((mp, h), F32) + _nbytes((slots, rows, f2), w_dtype)
                 + _nbytes((slots, srows, f2), F32))
    used += ((ar_shot & 1) + (ar_shot >> 1 & 1)) * _nbytes((n, mp, h), BF16)
    used += _nbytes((e, h), BF16) if gate_pre else 0
    used += (layers - 1) * (4 * _nbytes((mp, h), BF16) + 2 * _nbytes((mp, h), BF16))  # x2 scratch + 2nd inputs
    if layers == 2 and x2w:
        used += _nbytes((e, h), gate_dtype) + _nbytes((h, is2), sw_dtype) + _nbytes((is2 // 2, h), sw_dtype)
    if qkvn:  # y2, the qkv weight, its f32 accumulator and the per-chunk bf16 weight block, operands nw2 / sq
        used += (_nbytes((mp, h), BF16) + _nbytes((h, nq), jnp.float8_e4m3fn) * (not qkvn_late) + _nbytes((mp, nq), F32)
                 + _nbytes((h // n, _chunk(nq, QKV_CN)), BF16) + _nbytes((1, h), F32) + _nbytes((1, nq), F32))
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    in_specs = (([hbm] * 12 if "inany" in parse_probe(probe)[0] else
                 [vmem] * 7 + [hbm if wdma or "wany" in parse_probe(probe)[0] else vmem] * 3 + [hbm] * 2)
                + ([vmem] * 7 + [hbm if x2w else vmem] * 3 + [hbm] * 2) * (layers - 1)
                + ([vmem, hbm, vmem] if qkvn else []))
    out_specs = tuple([hbm if "outany" in parse_probe(probe)[0] else vmem] * len(outs))
    if ka_scope:  # phase-A / aliased buffers: their call-lifetime scratch entries become stand-ins
        scratch, used = _ka_scope_standins(scratch, used, ka_scope, qkvn, mp, h, rh, hier, n)
        if "o" in ka_scope:
            in_specs = (hbm, hbm) + tuple(in_specs[2:])
            used -= 2 * _nbytes((mp, h), BF16)
    if parts:
        return StageParts(kern=kern, outs=tuple(outs), in_specs=tuple(in_specs), out_specs=out_specs,
                          scratch=tuple(scratch), vmem_used=used, collective_id=COLLECTIVE_ID)
    assert not (stacked and (layers != 1 or "inany" in parse_probe(probe)[0])), "stacked: one layer, tw/ts in HBM"
    assert not shared_stacked or (wdma and layers == 1 and not parse_probe(probe)[0]), \
        "shared_stacked: wdma, one layer, no probe"
    kern = functools.partial(_scalars, kern, rank_axis is None, bool(hier))
    npre = int(bool(hier)) + int(rank_axis is None)
    if shared_stacked:
        kern = _shared_rows(kern, npre, stacked, int(shared_offset), is2, h)
    elif stacked:
        from vllm_torchtpu.kernels import stacked as stk

        kern = stk.layer_kernel(kern, npre, (10, 11))  # tw, ts (operand order of mega_moe.operands)
    if shared_stacked:  # s1 / s2 stacks are HBM refs (their row DMA'd into VMEM by _shared_rows)
        in_specs = list(in_specs)
        in_specs[5] = in_specs[6] = hbm
        in_specs = tuple(in_specs)
    return pl.pallas_call(
        kern, **extra,
        out_shape=tuple(outs),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            # The layout table is a second scalar-prefetch operand only with hier: without it the call has the
            # flat kernel's operand list (an extra SMEM operand per call measured ~+1.4 us/layer, L1 twin c4).
            num_scalar_prefetch=npre + int(bool(stacked or shared_stacked)),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=None if "nobarrier" in parse_probe(probe)[0] else COLLECTIVE_ID,
            vmem_limit_bytes=min(max(used + (12 << 20), 32 << 20), 60 << 20),
            # copts (M1 call-overhead arms): sdb = no default device barrier ahead of the call (the kernel's
            # own barrier-semaphore round still orders the ranks); dsc / dbc = no semaphore / bounds checks.
            **({"skip_device_barrier": True} if "sdb" in copts else {}),
            **({"disable_semaphore_checks": True} if "dsc" in copts else {}),
            **({"disable_bounds_checks": True} if "dbc" in copts else {})),
        name=f"mega_moe{'_x2' if layers == 2 else ''}{'_qkvn' if qkvn else ''}{'_stk' if stacked else ''}{'_bd2' if bd2 else ''}{'_h' + hier.replace('@', 'p') if hier else ''}{f'_ar2l{ar2l}' if ar2l else ''}-m{mp}-h{h}-e{e}-fs{fs}-n{n}",
    )


def mega_moe(x_attn, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, rank, row_mask=None, *,
             n, topk=4, routed_scale=2.0, eps=1e-6, slots=3, bd2=False, gate_ek=True, router_prec="bf16",
             act="swigluoai", debug=False, mutate=None, interpret=False, auto_bd2=True, probe=None, hier=None,
             wsplit=1, wdma=False, ar_shot=0, gate_pre=False, ar2l=None, second=None, rank_axis=None,
             copts=(), x2w=False, wdma_at="entry", qkv_next=None, layer=None, shared_stacked=False,
             shared_offset=0, stacked_tw=True, rh=None, router_t=None, gcol_body=False):
    """Per rank, under shard_map over the TP mesh (n ranks, rank = this device's mesh index).

    x_attn [T, H] bf16: this rank's o_proj partial. residual [T, H] bf16. norm_w [H] f32: the Gemma weight + 1.
    gate_w f32 [E, H] (gate_ek, F.linear layout) or [H, E]. bias [E] f32 (e_score_correction_bias).
    sh_w1 [H, 2 Is] e4m3 (gate slice | up slice), sh_s1 [2 Is]; sh_w2 [Is, H] e4m3, sh_s2 [H] (power-of-two
    per-channel scales, any float dtype). tw [E, rows, 2 Fs] fp4, ts [E, srows, 2 Fs] f32: the packed TP slices
    (moe_tp_dense_fp4.pack). row_mask [T] (nonzero = real row) or None: rows with 0 get zero routing weights
    (token_padding.zero_routing_weights_for_padding). Returns (all-reduced shared + routed [T, H] bf16, the new
    residual [T, H] bf16), plus (normed, routing table, shared, routed) when debug.

    auto_bd2 (default): the kernel picks the expert body by shape and ignores bd2, since both bodies give the
    same bits: the block-diagonal one when the padded rows are at least AUTO_BD2_MIN_ROWS and not a multiple of
    ROW_PACK (the single-block body pads its LHS to ROW_PACK rows and pops their results, the bd2 body's 2 x rows
    do not pad; 40 rows), else the single-block one (fewer instructions where nothing is padded or the body is not
    pop-bound). auto_bd2=False takes bd2 as given. probe: a timing-only removal arm (PROBES), never for
    production. wsplit: each expert record as that many row-slice DMAs (same bytes). wdma: the router and
    shared-expert weights are HBM operands the kernel DMAs into VMEM scratch at entry, under the barrier and the
    first all-reduce (same bits); wdma_at "entry" / "bar" / "ar1" starts those DMAs ahead of the barrier, after
    it, or once the first all-reduce's first-round sends are in flight (each waited right before its use).
    ar_shot: bit 0 / bit 1 run the first / second all-reduce as one round (every partial to every peer,
    rank-order f32 sum: same bits as the two-round protocol). gate_pre: the f32 -> bf16
    cast of the router weight runs under the first all-reduce's first round, off the router's path (same bits).

    hier = (layout table, mode, min_rows, max_rows) (tp_all_reduce_hier.layout_table, "ag" | "full";
    TPU_TP_PALLAS_ALL_REDUCE_HIER_{MODE,MIN_ROWS,ROWS}) or None: when the padded rows are in [min_rows, max_rows]
    and n == 8, both all-reduces run the two-level protocol in-kernel, with the bits of the served two-level
    kernel (full: not the flat kernel's); otherwise the flat protocol. Mode "rh" (or an "rh_<mode>[@parts]" form;
    table: tp_all_reduce_rh.layout_table) runs the RH protocol below on those rows instead.

    rh = (layout table, mode, parts, min_rows[, max_rows]) (tp_all_reduce_rh.layout_table, "bf16" | "i8" | "i8rs";
    TPU_TP_PALLAS_ALL_REDUCE_RH_{MODE,PARTS,MIN_ROWS,MAX_ROWS}) or None: when the padded rows are in [min_rows,
    max_rows], n == 8 and the RH layout applies, both all-reduces run tp_all_reduce_rh's protocol in-kernel with
    its bits (int8 modes on rows % 64 != 0 run bf16, as served); it takes precedence over hier (served order).
    Not with ar_shot. qkv_next composes with every all-reduce form (flat, hier, rh): its epilogue consumes the
    second all-reduce's chunks in the protocol's landing order.

    second (timing probe, M1): a second layer's (x_attn, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2,
    tw, ts, row_mask) run in the same call after this one (_kernel_x2); returns that layer's two outputs only.
    rank_axis: the shard_map mesh axis; the kernel takes its rank from lax.axis_index (rank is then unused, and
    the call has no rank scalar-prefetch operand). copts: call-level compiler options (sdb / dsc / dbc).

    qkv_next = (norm_w2 [H] f32 = the next layer's Gemma input-norm weight + 1, wq [H, Nq] e4m3, sq [Nq] power-of-two
    per-channel scale, eps2) or None (qkvn): the call also applies the next layer's residual add + RMSNorm and its
    qkv projection, overlapped with the second all-reduce's all-gather, and returns (next qkv [T, Nq] bf16, next
    residual = out + residual [T, H] bf16) instead of (out, residual). wq is pinned in HBM and DMA'd in-kernel at
    entry. The residual is bitwise; the qkv is bf16(x * w2) @ bf16(wq) with the rsqrt after the contraction
    (not the bits of the split-e4m3 qkv_proj).

    layer (int or traced int32; TPU_MINIMAX_M3_MK_BACKBONE): tw / ts are [L, E, ...] stacks read in place at that
    layer (the call's last scalar-prefetch operand); one layer only (no second), same bits. shared_stacked (needs
    layer and wdma): the shared expert's sh_w1 [L, H, 2 Is] / sh_w2 [L, Is, H] and its f32 scales sh_s1 [L, 2 Is] /
    sh_s2 [L, H] are stacks too, read at row layer + shared_offset; stacked_tw=False keeps tw / ts per-layer. Same
    bits.

    router_t ("t" / "n", gate_ek bf16 router): the router's logits and top-k in the experts-on-sublanes layout
    (_router_t), same routing table. gcol_body: each expert's routing-weight column is taken inside its expert body
    instead of at its DMA issue. Both same bits; see _kernel."""
    t, h = x_attn.shape
    e = gate_w.shape[0] if gate_ek else gate_w.shape[1]
    mp = padded_rows(t)
    if mutate is not None and mutate not in MUTATIONS:
        raise ValueError(mutate)
    parse_probe(probe)
    if layer is not None:
        if second is not None:
            raise ValueError("layer: one layer per call (no second)")
        if stacked_tw and ts.dtype != F32:
            raise ValueError(f"stacked ts must be float32, got {ts.dtype}")  # an astype would copy the stack
    if shared_stacked:
        if layer is None or not wdma:
            raise ValueError("shared_stacked needs layer and wdma")
        for nm, sc in (("sh_s1", sh_s1), ("sh_s2", sh_s2)):
            if sc.dtype != F32:
                raise ValueError(f"stacked {nm} must be float32, got {sc.dtype}")  # an astype would copy the stack
    _, rows, f2 = tw.shape[-3:]
    bd2_ok = (h // QB) % 2 == 0 and f2 // 2 // QB >= 2
    if auto_bd2:
        bd2 = mp >= AUTO_BD2_MIN_ROWS and mp % ROW_PACK != 0
    bd2 = bool(bd2) and bd2_ok
    pad = ((0, mp - t), (0, 0))

    def operands(x_attn, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, row_mask):
        xa = jnp.pad(x_attn, pad) if mp != t else x_attn
        res = jnp.pad(residual, pad) if mp != t else residual
        if row_mask is None:
            mask = (jnp.arange(mp) < t).astype(F32).reshape(mp, 1)
        else:
            mask = jnp.pad((row_mask.reshape(-1) != 0).astype(F32), (0, mp - t)).reshape(mp, 1)
        if wdma:
            # The BlockSpec memory space is only the kernel's view: without a constraint on the operand XLA still
            # copies these weights into VMEM ahead of the call (serial copy-start/done, measured c1 j-d05e4aa8) and
            # the in-kernel DMA is then VMEM -> VMEM. Pin them in HBM so the kernel's DMA is the only copy.
            gate_w, sh_w1, sh_w2 = (pltpu.with_memory_space_constraint(w, pltpu.HBM) for w in (gate_w, sh_w1, sh_w2))
        if shared_stacked:
            s1, s2 = sh_s1, sh_s2  # [L, 2 Is] / [L, H] f32 stacks, read in place
        else:
            s1, s2 = sh_s1.reshape(1, -1).astype(F32), sh_s2.reshape(1, h).astype(F32)
        return (xa, res, norm_w.reshape(1, h).astype(F32), bias.reshape(1, e).astype(F32), mask,
                s1, s2, gate_w, sh_w1, sh_w2, tw, ts)
    hier_mode = None
    tab = None
    if rh is not None:
        r_tab, r_mode, r_parts, r_min, *r_max = rh
        if r_mode not in RH_MODES:
            raise ValueError(r_mode)
        r_max = r_max[0] if r_max else 1 << 30
        if n == rh_ar._N and 0 < r_min <= mp <= r_max and rh_ar.supported(mp, h):
            hier_mode, tab = rh_normalize(f"rh_{r_mode}@{int(r_parts)}", mp, h, n), jnp.asarray(r_tab, jnp.int32)
    if hier is not None and hier_mode is None:
        h_tab, h_mode, h_min, h_max = hier
        if rh_form(h_mode) is not None:  # "rh" / "rh_<mode>[@parts]": the RH protocol on these rows
            if n == rh_ar._N and h_min <= mp <= h_max and rh_ar.supported(mp, h):
                hier_mode, tab = rh_normalize(h_mode, mp, h, n), jnp.asarray(h_tab, jnp.int32)
        elif h_mode not in hier_ar.MODES:
            raise ValueError(h_mode)
        elif n == hier_ar._N and h_min <= mp <= h_max and h % (n * 128) == 0:
            hier_mode, tab = h_mode, jnp.asarray(h_tab, jnp.int32)
    call = _build(n, mp, h, e, topk, int(sh_w1.shape[-1]), rows, int(ts.shape[-2]), f2, slots, float(eps),
                  float(routed_scale), bool(gate_ek), router_prec, bool(bd2), bool(debug), mutate, act,
                  jnp.dtype(gate_w.dtype), jnp.dtype(tw.dtype), jnp.dtype(sh_w1.dtype), bool(interpret), probe,
                  hier_mode, int(wsplit), bool(wdma), int(ar_shot), bool(gate_pre and router_prec != "f32"),
                  None if ar2l is None or hier_mode is not None else int(ar2l), 1 if second is None else 2,
                  rank_axis, frozenset(copts), bool(x2w and second is not None),
                  wdma_at if wdma else "entry", 0 if qkv_next is None else int(qkv_next[1].shape[1]),
                  1e-6 if qkv_next is None else float(qkv_next[3]), stacked=layer is not None and stacked_tw,
                  shared_stacked=bool(shared_stacked), shared_offset=int(shared_offset), router_t=router_t,
                  gcol_body=bool(gcol_body))
    if wdma_at not in ("entry", "bar", "ar1"):
        raise ValueError(wdma_at)
    if set(copts) - {"sdb", "dsc", "dbc"}:
        raise ValueError(copts)
    pre = (() if rank_axis is not None else (rank.reshape(1).astype(jnp.int32),)) + ((tab,) if hier_mode else ())
    if layer is not None and (stacked_tw or shared_stacked):
        from vllm_torchtpu.kernels import stacked as stk

        pre += (stk.layer_index(layer),)
    ops = operands(x_attn, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, row_mask)
    if second is not None:
        ops += operands(*second)
    if qkv_next is not None:
        nw2, wq, sq, _ = qkv_next
        ops += (nw2.reshape(1, h).astype(F32), pltpu.with_memory_space_constraint(wq, pltpu.HBM),
                sq.reshape(1, -1).astype(F32))
    outs = call(*pre, *ops)
    outs = [o[:t] for o in outs]
    if debug:
        return outs[0], outs[1], tuple(outs[2:])
    return outs[0], outs[1]
