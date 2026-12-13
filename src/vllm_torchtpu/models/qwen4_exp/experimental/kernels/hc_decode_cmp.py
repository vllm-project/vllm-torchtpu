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
"""Decode HyperConnection mix with every HBM transfer issued at entry.

The same unit as ``hc_decode.py`` (the previous HC's combine, the per-branch
RMS norm, the low-rank down/SiLU/up gate, the sigmoid-weighted branch mean and
the combine's injection gate), laid out after serving-roofline's ``hc``
template (bottomup/templates/hc.py, v2-cmp-int):

* Rows and weights are copied by hand, all started at entry and waited where
  first used, one stream's 2,560 columns at a time: the stream's input rows,
  then its down-projection slab, then the up-projection slabs. Each stream's
  combined rows go back to HBM as soon as they are formed, so only the last
  writes are exposed.
* The inject rows are copied below the down rows ([down; inject; unused] in
  one [384, W] VMEM buffer), so the injection logits come from the down
  projection's second MXU column tile and cost no VPU work.
* The combine and norm run on 16-row pieces in 256-lane chunks, the sum of
  squares kept in 128 lanes; the norm weight plus one is formed once.
* The mean's sigmoid is ``(1 + tanh(u / 2)) / 2`` with the half folded into
  the gate (halving is exact in bf16 and in the f32 dot) and into the mean's
  scale: one EUP op an element.

Rounding boundaries are the served decode kernel's:

* prologue: h = bf16(f32(residual) + f32(block) * injection_prev[:, b])
* norm = bf16(f32(h) * rsqrt(mean(h^2) + eps) * (1 + f32(w))) per branch
* gate = bf16(silu(f32(bf16(norm @ down^T) / hc)))
* mixed = bf16(sum_b(sigmoid(f32(bf16(gate @ up_b^T))) * f32(norm_b)) / hc)
* injection = 2 * sigmoid(f32(bf16(norm @ inject^T)) / hc), kept in f32

It differs from ``hc_decode.py`` in the summation orders (the sum of squares,
the dots, the injection logits now on the MXU) and in the sigmoid's
implementation: ulp-level differences that can move a bf16 rounding.

The input layouts are the served ones (``down`` [lowrank, W], ``up``
[W, lowrank], ``inject`` [hc, W]), so the module's parameters and their first
use order are unchanged.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode import hc_decode_mix

# Row counts the kernel takes: whole 16-row pieces up to 256 rows. Other
# counts run ``hc_decode.py``.
MAX_TOKENS = 256
PIECE = 16
CHUNK = 256
LANES = 128


# (lookahead, overlap, up_whole): MiB of copies kept in flight ahead of the
# one being waited (a large number issues all at entry), the next stream's norm
# in one block with the previous down dot, one up dot for all streams. The
# default is the fastest form timed on TPU7x (<job>, tools/hc_cmp/bench.py):
# 15.3 us a call at 256 rows against 17.9 with a 4 MiB budget and 21.8 with
# every copy at entry and no overlap.
DEFAULT_OPTS = (("lookahead", 8), ("overlap", True), ("up_whole", True))
BLOCK_DMA_DEFAULT_OPTS = (("lookahead", 16), ("overlap", True), ("up_whole", True))


def cmp_applies(tokens: int) -> bool:
    """Whether ``tokens`` rows run this kernel (a concrete count)."""
    return PIECE <= tokens <= MAX_TOKENS and tokens % PIECE == 0


class _NoCopy:
    """A copy left out by ``mode="compute"``."""

    def start(self):
        pass

    def wait(self):
        pass


def _lane_column(values, column: int):
    """``values[:, column:column + 1]`` as a masked lane reduction (exact)."""
    lanes = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
    return jnp.sum(jnp.where(lanes == column, values, 0.0), axis=1, keepdims=True)


def _kernel(
    *refs,
    tokens: int,
    branches: int,
    hidden: int,
    lowrank: int,
    eps: float,
    prologue: bool,
    inject: bool,
    mode: str,
    lookahead: int,
    overlap: bool,
    up_whole: bool,
    single_pass_vreg: bool = False,
):
    # mode (timing only): "full"; "dma" runs the copies and no compute;
    # "compute" runs the compute and no copies.
    compute = mode != "dma"
    refs = list(refs)
    if prologue:
        res_hbm, blk_hbm, pinj_hbm = refs[:3]
        refs = refs[3:]
    else:
        res_hbm = refs.pop(0)
        blk_hbm = pinj_hbm = None
    w_hbm, down_hbm, up_hbm = refs[:3]
    refs = refs[3:]
    injw_hbm = refs.pop(0) if inject else None
    mixed_hbm = refs.pop(0)
    injo_hbm = refs.pop(0) if inject else None
    h_hbm = refs.pop(0) if prologue else None
    (res_vm, w_vm, w1_vm, dn_vm, up_vm, xn_vm, y_vm, acc_vm, mixed_vm) = refs[:9]
    refs = refs[9:]
    if prologue:
        blk_vm, pinj_vm = refs[:2]
        refs = refs[2:]
    injo_vm = refs.pop(0) if inject else None
    (sems,) = refs

    rows = tokens
    width = branches * hidden
    pieces = rows // PIECE
    chunks = hidden // CHUNK

    def stream(b):
        return pl.ds(b * hidden, hidden)

    # Semaphores: 0..hc-1 input rows by stream, hc..2hc-1 down slabs,
    # 2hc..3hc-1 up slabs, 3hc block, 3hc+1 prev injection, 3hc+2 norm weight,
    # 3hc+3 inject rows, 3hc+4..4hc+3 combined rows out, 4hc+4 mixed out,
    # 4hc+5 injection out.
    s_rows, s_dn, s_up = 0, branches, 2 * branches
    s_blk, s_pinj, s_w, s_inj = (3 * branches + i for i in range(4))
    s_h = 3 * branches + 4
    s_mixed, s_injo = 4 * branches + 4, 4 * branches + 5

    def copy(src, dst, sem):
        if mode == "compute":
            return _NoCopy()
        return pltpu.make_async_copy(src, dst, sems.at[sem])

    rows_in = [
        copy(res_hbm.at[:, stream(b)], res_vm.at[:, stream(b)], s_rows + b)
        for b in range(branches)
    ]
    dn_in = [
        copy(
            down_hbm.at[:, stream(b)],
            dn_vm.at[pl.ds(0, lowrank), stream(b)],
            s_dn + b,
        )
        for b in range(branches)
    ]
    up_in = [
        copy(up_hbm.at[stream(b), :], up_vm.at[stream(b), :], s_up + b)
        for b in range(branches)
    ]
    w_in = copy(w_hbm, w_vm, s_w)
    blk_in = copy(blk_hbm, blk_vm, s_blk) if prologue else None
    pinj_in = copy(pinj_hbm, pinj_vm, s_pinj) if prologue else None
    inj_in = (
        copy(injw_hbm, dn_vm.at[pl.ds(lowrank, branches), :], s_inj) if inject else None
    )

    # Copies in consumption order. All in flight at once share the HBM port,
    # so the first stream's rows would land late: a copy starts once the
    # copies started ahead of it and not yet waited hold less than
    # ``lookahead`` MiB.
    T, H, W, R = rows, hidden, width, lowrank
    queue = [(rows_in[0], T * H * 2)]
    if prologue:
        queue += [(blk_in, T * H * 2), (pinj_in, T * LANES * 4)]
    queue += [(w_in, W * 2)]
    if inject:
        queue += [(inj_in, branches * W * 2)]
    queue += [(dn_in[0], R * H * 2)]
    for b in range(1, branches):
        queue += [(rows_in[b], T * H * 2), (dn_in[b], R * H * 2)]
    queue += [(c, H * LANES * 3 * 2) for c in up_in]
    budget = lookahead << 20
    state = dict(started=0, waited=-1)

    def pump():
        while state["started"] < len(queue):
            i = state["started"]
            held = sum(n for _, n in queue[state["waited"] + 1 : i])
            if i > state["waited"] + 1 and held + queue[i][1] > budget:
                break
            queue[i][0].start()
            state["started"] += 1

    def need(c):
        i = next(j for j, (q, _) in enumerate(queue) if q is c)
        while state["started"] <= i:
            queue[state["started"]][0].start()
            state["started"] += 1
        c.wait()
        state["waited"] = max(state["waited"], i)
        pump()

    pump()

    need(w_in)
    if compute:
        # The norm weight plus one, f32, broadcast over a piece's 16 rows.
        w1_vm[...] = jnp.broadcast_to(
            1.0 + w_vm[...].astype(jnp.float32)[None, :], (PIECE, width)
        )
    if prologue:
        need(blk_in)
        need(pinj_in)

    def piece(p, b):
        r0 = p if isinstance(p, int) else pl.multiple_of(p * PIECE, PIECE)
        prs = pl.ds(r0, PIECE)
        if prologue:
            ib = jnp.broadcast_to(_lane_column(pinj_vm[prs, :], b), (PIECE, CHUNK))
        ss = None
        for k in range(chunks):
            cols = pl.ds(b * hidden + k * CHUNK, CHUNK)
            if prologue:
                blk = blk_vm[prs, pl.ds(k * CHUNK, CHUNK)].astype(jnp.float32)
                hb = (res_vm[prs, cols].astype(jnp.float32) + blk * ib).astype(
                    jnp.bfloat16
                )
                res_vm[prs, cols] = hb
            else:
                hb = res_vm[prs, cols]
            for q in range(CHUNK // LANES):
                vq = hb[:, q * LANES : (q + 1) * LANES].astype(jnp.float32)
                ss = vq * vq if ss is None else ss + vq * vq
        rs = jax.lax.rsqrt(jnp.sum(ss, axis=1, keepdims=True) / hidden + eps)
        rb = jnp.broadcast_to(rs, (PIECE, CHUNK))
        for k in range(chunks):
            cols = pl.ds(b * hidden + k * CHUNK, CHUNK)
            v = res_vm[prs, cols].astype(jnp.float32)
            xn_vm[prs, cols] = (v * rb * w1_vm[:, cols]).astype(jnp.bfloat16)

    def down_dot(c):
        if inject and c == 0:
            need(inj_in)
        need(dn_in[c])
        if not compute:
            return
        part = jax.lax.dot_general(
            xn_vm[:, stream(c)],
            dn_vm[:, stream(c)],
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if c == 0:
            y_vm[...] = part
        else:
            y_vm[...] += part

    h_out = []
    for b in range(branches):
        need(rows_in[b])
        if overlap and b >= 1:
            # Stream b's norm, unrolled, in one block with stream b - 1's down
            # dot: the scheduler packs the VPU work beside the MXU work.
            down_dot(b - 1)
            if compute:
                for p in range(pieces):
                    piece(p * PIECE, b)
        elif compute:
            jax.lax.fori_loop(
                0, pieces, lambda p, c, b=b: (piece(p, b), c)[1], jnp.int32(0)
            )
        if prologue:
            out = copy(res_vm.at[:, stream(b)], h_hbm.at[:, stream(b)], s_h + b)
            out.start()
            h_out.append(out)
        if not overlap:
            down_dot(b)
    if overlap:
        down_dot(branches - 1)

    # Gate on the low-rank columns, halved (exact): the up dot then gives
    # u / 2, and 2 sigmoid(bf16(u)) = 1 + tanh(bf16(u / 2)).
    if compute:
        y = y_vm[:, pl.ds(0, lowrank)]
        z = y.astype(jnp.bfloat16).astype(jnp.float32) / branches
        z = z.astype(jnp.bfloat16).astype(jnp.float32)
        gate_half = (z * (0.5 * jax.nn.sigmoid(z))).astype(jnp.bfloat16)

    if inject and compute:
        # The inject rows' logits sit in lanes lowrank % 128 + j of the
        # 128-lane tile that holds column lowrank.
        tile0 = lowrank // LANES * LANES
        lane0 = lowrank - tile0
        logits = y_vm[:, pl.ds(tile0, LANES)]
        gates = 2.0 * jax.nn.sigmoid(
            logits.astype(jnp.bfloat16).astype(jnp.float32) / branches
        )
        shape = (rows, branches)
        lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        injection = jnp.zeros(shape, jnp.float32)
        for j in range(branches):
            injection = jnp.where(lanes == j, _lane_column(gates, lane0 + j), injection)
        injo_vm[...] = injection
    if inject:
        injo_out = copy(injo_vm, injo_hbm, s_injo)
        injo_out.start()

    def mix_term(u_half, b):
        u = u_half.astype(jnp.bfloat16).astype(jnp.float32)
        return (1.0 + jnp.tanh(u)) * xn_vm[:, stream(b)].astype(jnp.float32)

    if up_whole:
        for b in range(branches):
            need(up_in[b])
    for b in range(branches):
        if not up_whole:
            need(up_in[b])
        if not compute:
            continue
        if up_whole:
            if b == 0:
                u_all = jax.lax.dot_general(
                    gate_half,
                    up_vm[...],
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            term = mix_term(u_all[:, b * hidden : (b + 1) * hidden], b)
        else:
            u_half = jax.lax.dot_general(
                gate_half,
                up_vm[stream(b), :],
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            term = mix_term(u_half, b)
        if b == 0:
            acc_vm[...] = term
        elif b < branches - 1:
            acc_vm[...] += term
        else:
            mixed_vm[...] = ((acc_vm[...] + term) * (0.5 / branches)).astype(
                jnp.bfloat16
            )
    mixed_out = copy(mixed_vm, mixed_hbm, s_mixed)
    mixed_out.start()

    for out in h_out:
        out.wait()
    if inject:
        injo_out.wait()
    mixed_out.wait()


def _kernel_block_dma(
    *refs,
    tokens: int,
    branches: int,
    hidden: int,
    lowrank: int,
    eps: float,
    prologue: bool,
    inject: bool,
    up_transposed: bool,
    nblocks: int,
    piece_rows: int,
    chunk: int,
    mode: str,
    lookahead: int,
    overlap: bool,
    up_whole: bool,
    single_pass_vreg: bool = False,
):
    del overlap  # geometry decided in caller via nblocks
    compute = mode != "dma"
    refs_list = list(refs)
    if prologue:
        res_hbm, blk_hbm, pinj_hbm = refs_list[:3]
        refs_list = refs_list[3:]
    else:
        res_hbm = refs_list.pop(0)
        blk_hbm = pinj_hbm = None
    w_hbm, down_hbm, up_hbm = refs_list[:3]
    refs_list = refs_list[3:]
    injw_hbm = refs_list.pop(0) if inject else None
    mixed_hbm = refs_list.pop(0)
    injo_hbm = refs_list.pop(0) if inject else None
    h_hbm = refs_list.pop(0) if prologue else None
    if single_pass_vreg:
        (res_vm, w_vm, w1_vm, dn_vm, up_vm, xn_vm, y_vm, mixed_vm) = refs_list[:8]
        acc_vm = None
        refs_list = refs_list[8:]
    else:
        (res_vm, w_vm, w1_vm, dn_vm, up_vm, xn_vm, y_vm, acc_vm, mixed_vm) = refs_list[
            :9
        ]
        refs_list = refs_list[9:]
    if prologue:
        blk_vm, pinj_vm, pcol_vm = refs_list[:3]
        refs_list = refs_list[3:]
    else:
        pcol_vm = None
    injo_vm = refs_list.pop(0) if inject else None
    (sems,) = refs_list

    width = branches * hidden
    block_rows = tokens // nblocks
    pieces = block_rows // piece_rows
    chunks = hidden // chunk
    w_rows = w1_vm.shape[0]

    def stream(b):
        return pl.ds(b * hidden, hidden)

    def rblk(i):
        return pl.ds(i * block_rows, block_rows)

    # Semaphores:
    # 0..nblocks-1: rows_in
    # nblocks..2*nblocks-1: blk_in
    # 2*nblocks..3*nblocks-1: h_out
    # 3*nblocks..4*nblocks-1: mixed_out
    # 4*nblocks + 0..5: dn_in, up_in, w_in, pinj_in, inj_in, injo_out
    s_rows = 0
    s_blk = nblocks
    s_h = 2 * nblocks
    s_mixed = 3 * nblocks
    s_dn = 4 * nblocks
    s_up = s_dn + 1
    s_w = s_dn + 2
    s_pinj = s_dn + 3
    s_inj = s_dn + 4
    s_injo = s_dn + 5

    def copy(src, dst, sem):
        if mode == "compute":
            return _NoCopy()
        return pltpu.make_async_copy(src, dst, sems.at[sem])

    rows_in = [
        copy(res_hbm.at[rblk(i), :], res_vm.at[rblk(i), :], s_rows + i)
        for i in range(nblocks)
    ]
    blk_in = (
        [
            copy(blk_hbm.at[rblk(i), :], blk_vm.at[rblk(i), :], s_blk + i)
            for i in range(nblocks)
        ]
        if prologue
        else [None] * nblocks
    )
    dn_in = copy(down_hbm, dn_vm.at[pl.ds(0, lowrank), :], s_dn)
    up_in = copy(up_hbm, up_vm, s_up)
    w_in = copy(w_hbm, w_vm, s_w)
    pinj_in = copy(pinj_hbm, pinj_vm, s_pinj) if prologue else None
    inj_in = (
        copy(injw_hbm, dn_vm.at[pl.ds(lowrank, branches), :], s_inj) if inject else None
    )

    H, W, R = hidden, width, lowrank
    queue = [(rows_in[0], block_rows * W * 2)]
    if prologue:
        queue += [(blk_in[0], block_rows * H * 2), (pinj_in, tokens * LANES * 4)]
    queue += [(w_in, W * 2)]
    if inject:
        queue += [(inj_in, branches * W * 2)]
    for i in range(1, nblocks):
        queue.append((rows_in[i], block_rows * W * 2))
        if prologue:
            queue.append((blk_in[i], block_rows * H * 2))
    queue += [(dn_in, R * W * 2), (up_in, W * R * 2)]
    budget = lookahead << 20
    state = dict(started=0, waited=-1)

    def pump():
        while state["started"] < len(queue):
            i = state["started"]
            held = sum(n for _, n in queue[state["waited"] + 1 : i])
            if i > state["waited"] + 1 and held + queue[i][1] > budget:
                break
            queue[i][0].start()
            state["started"] += 1

    def need(c):
        i = next(j for j, (q, _) in enumerate(queue) if q is c)
        while state["started"] <= i:
            queue[state["started"]][0].start()
            state["started"] += 1
        c.wait()
        state["waited"] = max(state["waited"], i)
        pump()

    pump()

    need(w_in)
    if compute:
        w1_vm[...] = jnp.broadcast_to(
            1.0 + w_vm[...].astype(jnp.float32)[None, :], (w_rows, width)
        )
    if prologue:
        need(pinj_in)
        if compute:
            pv = pinj_vm[...]
            for b in range(branches):
                pcol_vm[:, pl.ds(b * LANES, LANES)] = jnp.broadcast_to(
                    _lane_column(pv, b), (tokens, LANES)
                )

    def norm_block(i):
        if not compute:
            return
        rbase = i * block_rows
        for p in range(pieces):
            prs = pl.ds(rbase + p * piece_rows, piece_rows)
            for b in range(branches):
                if prologue:
                    ib = jnp.concatenate(
                        [pcol_vm[prs, pl.ds(b * LANES, LANES)]] * (chunk // LANES),
                        axis=1,
                    )
                ss = None
                hbs = [] if single_pass_vreg else None
                for k in range(chunks):
                    cols = pl.ds(b * hidden + k * chunk, chunk)
                    if prologue:
                        blk = blk_vm[prs, pl.ds(k * chunk, chunk)].astype(jnp.float32)
                        hb = (res_vm[prs, cols].astype(jnp.float32) + blk * ib).astype(
                            jnp.bfloat16
                        )
                        res_vm[prs, cols] = hb
                    else:
                        hb = res_vm[prs, cols]
                    if hbs is not None:
                        hbs.append(hb)
                    for q in range(chunk // LANES):
                        vq = hb[:, q * LANES : (q + 1) * LANES].astype(jnp.float32)
                        ss = vq * vq if ss is None else ss + vq * vq
                rs = jax.lax.rsqrt(jnp.sum(ss, axis=1, keepdims=True) / hidden + eps)
                rb = jnp.broadcast_to(rs, (piece_rows, chunk))
                for k in range(chunks):
                    cols = pl.ds(b * hidden + k * chunk, chunk)
                    v = (
                        hbs[k].astype(jnp.float32)
                        if hbs is not None
                        else res_vm[prs, cols].astype(jnp.float32)
                    )
                    w1 = jnp.broadcast_to(w1_vm[pl.ds(0, 1), cols], (piece_rows, chunk))
                    xn_vm[prs, cols] = (v * rb * w1).astype(jnp.bfloat16)

    def down_dot(i):
        if not compute:
            return
        y_vm[rblk(i), :] = jax.lax.dot_general(
            xn_vm[rblk(i), :],
            dn_vm[...],
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def gate_inj(i):
        if not compute:
            return None
        y = y_vm[rblk(i), pl.ds(0, lowrank)]
        z = y.astype(jnp.bfloat16).astype(jnp.float32) / branches
        z = z.astype(jnp.bfloat16).astype(jnp.float32)
        gate_half = (z * (0.5 * jax.nn.sigmoid(z))).astype(jnp.bfloat16)
        if inject:
            tile0 = lowrank // LANES * LANES
            lane0 = lowrank - tile0
            logits = y_vm[rblk(i), pl.ds(tile0, LANES)]
            gates = 2.0 * jax.nn.sigmoid(
                logits.astype(jnp.bfloat16).astype(jnp.float32) / branches
            )
            shape = (block_rows, branches)
            lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
            injection = jnp.zeros(shape, jnp.float32)
            for j in range(branches):
                injection = jnp.where(
                    lanes == j, _lane_column(gates, lane0 + j), injection
                )
            injo_vm[rblk(i), :] = injection
        return gate_half

    def mix_term(u_half, i, b):
        u = u_half.astype(jnp.bfloat16).astype(jnp.float32)
        return (1.0 + jnp.tanh(u)) * xn_vm[rblk(i), stream(b)].astype(jnp.float32)

    h_out = []
    need(rows_in[0])
    if prologue:
        need(blk_in[0])
    norm_block(0)
    if prologue:
        out0 = copy(res_vm.at[rblk(0), :], h_hbm.at[rblk(0), :], s_h)
        out0.start()
        h_out.append(out0)

    if inject:
        need(inj_in)
    need(dn_in)
    if nblocks == 2:
        need(rows_in[1])
        if prologue:
            need(blk_in[1])
        # Pair block-0 down dot (MXU) with block-1 combine+norm (VPU), then
        # block-1 down dot (MXU) with block-0 gate/inject (VPU).
        down_dot(0)
        norm_block(1)
        if prologue:
            out1 = copy(res_vm.at[rblk(1), :], h_hbm.at[rblk(1), :], s_h + 1)
            out1.start()
            h_out.append(out1)
        down_dot(1)
        ghs = [gate_inj(0), gate_inj(1)]
    else:
        down_dot(0)
        ghs = [gate_inj(0)]

    if inject:
        injo_out = copy(injo_vm, injo_hbm, s_injo)
        injo_out.start()

    need(up_in)
    up_dim = (((1,), (0,)), ((), ())) if up_transposed else (((1,), (1,)), ((), ()))
    mixed_outs = []
    for i in range(nblocks):
        if compute:
            if up_whole:
                u_all = jax.lax.dot_general(
                    ghs[i],
                    up_vm[...],
                    dimension_numbers=up_dim,
                    preferred_element_type=jnp.float32,
                )
            if single_pass_vreg:
                acc = None
                for b in range(branches):
                    if up_whole:
                        u_half = u_all[:, b * hidden : (b + 1) * hidden]
                    else:
                        up_slice = (
                            up_vm[:, stream(b)]
                            if up_transposed
                            else up_vm[stream(b), :]
                        )
                        u_half = jax.lax.dot_general(
                            ghs[i],
                            up_slice,
                            dimension_numbers=up_dim,
                            preferred_element_type=jnp.float32,
                        )
                    term = mix_term(u_half, i, b)
                    acc = term if b == 0 else acc + term
                mixed_vm[rblk(i), :] = (acc * (0.5 / branches)).astype(jnp.bfloat16)
            else:
                for b in range(branches):
                    if up_whole:
                        u_half = u_all[:, b * hidden : (b + 1) * hidden]
                    else:
                        up_slice = (
                            up_vm[:, stream(b)]
                            if up_transposed
                            else up_vm[stream(b), :]
                        )
                        u_half = jax.lax.dot_general(
                            ghs[i],
                            up_slice,
                            dimension_numbers=up_dim,
                            preferred_element_type=jnp.float32,
                        )
                    term = mix_term(u_half, i, b)
                    if b == 0:
                        acc_vm[...] = term
                    elif b < branches - 1:
                        acc_vm[...] += term
                    else:
                        mixed_vm[rblk(i), :] = (
                            (acc_vm[...] + term) * (0.5 / branches)
                        ).astype(jnp.bfloat16)
        mo = copy(mixed_vm.at[rblk(i), :], mixed_hbm.at[rblk(i), :], s_mixed + i)
        mo.start()
        mixed_outs.append(mo)

    for out in h_out:
        out.wait()
    if inject:
        injo_out.wait()
    for mo in mixed_outs:
        mo.wait()


def hc_decode_mix_auto(
    x,
    weight,
    down,
    up,
    inject_weight=None,
    *,
    branches: int,
    hidden: int,
    eps: float,
    block=None,
    prev_injection=None,
    max_tile=0,
    interpret=False,
    up_transposed: bool = False,
    block_dma: bool | None = None,
    single_pass_vreg: bool | None = None,
):
    """``hc_decode_mix_cmp`` where ``cmp_applies``, else ``hc_decode_mix``.

    The choice is made on the concrete row count of the traced bucket, so the
    torch-side gate (``decode_token_tile``) is unchanged.
    """
    use_block_dma = (
        bool(envs.VLLM_TPU_HC_CMP_BLOCK_DMA) if block_dma is None else bool(block_dma)
    )
    kwargs = dict(
        branches=branches,
        hidden=hidden,
        eps=eps,
        block=block,
        prev_injection=prev_injection,
        interpret=interpret,
    )
    if use_block_dma:
        if cmp_applies(x.shape[0]):
            return hc_decode_mix_cmp(
                x,
                weight,
                down,
                up,
                inject_weight,
                up_transposed=up_transposed,
                block_dma=True,
                single_pass_vreg=single_pass_vreg,
                **kwargs,
            )
        return hc_decode_mix(
            x,
            weight,
            down,
            up,
            inject_weight,
            max_tile=max_tile,
            up_transposed=up_transposed,
            **kwargs,
        )
    if cmp_applies(x.shape[0]):
        return hc_decode_mix_cmp(
            x,
            weight,
            down,
            up,
            inject_weight,
            up_transposed=up_transposed,
            block_dma=False,
            **kwargs,
        )
    return hc_decode_mix(
        x, weight, down, up, inject_weight, max_tile=max_tile, **kwargs
    )


def hc_decode_mix_cmp(
    x,
    weight,
    down,
    up,
    inject_weight=None,
    *,
    branches: int,
    hidden: int,
    eps: float,
    block=None,
    prev_injection=None,
    interpret=False,
    up_transposed: bool = False,
    block_dma: bool | None = None,
    single_pass_vreg: bool | None = None,
    _mode="full",
    _opts=None,
):
    """``hc_decode.hc_decode_mix`` for ``cmp_applies`` row counts.

    Same arguments and returns: ``(mixed, injection)`` (``injection`` None
    without ``inject_weight``), plus the combined hyper input with ``block``.
    """
    use_block_dma = (
        bool(envs.VLLM_TPU_HC_CMP_BLOCK_DMA) if block_dma is None else bool(block_dma)
    )
    use_single_pass_vreg = (
        bool(envs.VLLM_TPU_HC_CMP_SINGLE_PASS_VREG)
        if single_pass_vreg is None
        else bool(single_pass_vreg)
    )
    if use_block_dma:
        return _hc_decode_mix_cmp_block_dma(
            x,
            weight,
            down,
            up,
            inject_weight,
            block,
            prev_injection,
            branches=branches,
            hidden=hidden,
            eps=eps,
            interpret=interpret,
            up_transposed=up_transposed,
            single_pass_vreg=use_single_pass_vreg,
            mode=_mode,
            opts=_opts or BLOCK_DMA_DEFAULT_OPTS,
        )
    if up_transposed:
        raise ValueError(
            "HC decode mix (cmp) up_transposed requires VLLM_TPU_HC_CMP_BLOCK_DMA=1"
        )
    return _hc_decode_mix_cmp(
        x,
        weight,
        down,
        up,
        inject_weight,
        block,
        prev_injection,
        branches=branches,
        hidden=hidden,
        eps=eps,
        interpret=interpret,
        mode=_mode,
        opts=_opts or DEFAULT_OPTS,
    )


@functools.partial(
    jax.jit, static_argnames=("branches", "hidden", "eps", "interpret", "mode", "opts")
)
def _hc_decode_mix_cmp(
    x,
    weight,
    down,
    up,
    inject_weight,
    block,
    prev_injection,
    *,
    branches,
    hidden,
    eps,
    interpret,
    mode,
    opts,
):
    tokens, width = x.shape
    lowrank = down.shape[0]
    prologue = block is not None
    inject = inject_weight is not None
    down_rows = -(-(lowrank + (branches if inject else 0)) // LANES) * LANES
    if (
        not cmp_applies(tokens)
        or width != branches * hidden
        or hidden % CHUNK
        or weight.shape != (width,)
        or down.shape != (lowrank, width)
        or up.shape != (width, lowrank)
        or (inject and inject_weight.shape != (branches, width))
        or (prologue and block.shape != (tokens, hidden))
        or (prologue and prev_injection.shape != (tokens, branches))
        or (prologue and prev_injection.dtype != jnp.float32)
        or any(
            a.dtype != jnp.bfloat16
            for a in (x, weight, down, up)
            + ((inject_weight,) if inject else ())
            + ((block,) if prologue else ())
        )
    ):
        raise ValueError("HC decode mix (cmp) requires BF16 16-row pieces")

    any_space = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    n_in = (3 if prologue else 1) + (4 if inject else 3)
    out_shape = [jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)]
    if inject:
        out_shape.append(jax.ShapeDtypeStruct((tokens, branches), jnp.float32))
    if prologue:
        out_shape.append(jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16))
    scratch = [
        pltpu.VMEM((tokens, width), jnp.bfloat16),  # res_vm (rows in, h)
        pltpu.VMEM((width,), jnp.bfloat16),  # w_vm
        pltpu.VMEM((PIECE, width), jnp.float32),  # w1_vm
        pltpu.VMEM((down_rows, width), jnp.bfloat16),  # dn_vm [down; inject]
        pltpu.VMEM((width, lowrank), jnp.bfloat16),  # up_vm
        pltpu.VMEM((tokens, width), jnp.bfloat16),  # xn_vm
        pltpu.VMEM((tokens, down_rows), jnp.float32),  # y_vm
        pltpu.VMEM((tokens, hidden), jnp.float32),  # acc_vm
        pltpu.VMEM((tokens, hidden), jnp.bfloat16),  # mixed_vm
    ]
    if prologue:
        scratch += [
            pltpu.VMEM((tokens, hidden), jnp.bfloat16),  # blk_vm
            pltpu.VMEM((tokens, branches), jnp.float32),  # pinj_vm
        ]
    if inject:
        scratch.append(pltpu.VMEM((tokens, branches), jnp.float32))  # injo_vm
    scratch.append(pltpu.SemaphoreType.DMA((4 * branches + 6,)))
    args = [x, block, prev_injection] if prologue else [x]
    args += [weight, down, up] + ([inject_weight] if inject else [])
    outs = pl.pallas_call(
        functools.partial(
            _kernel,
            tokens=tokens,
            branches=branches,
            hidden=hidden,
            lowrank=lowrank,
            eps=eps,
            prologue=prologue,
            inject=inject,
            mode=mode,
            **dict(opts),
        ),
        in_specs=[any_space] * n_in,
        out_specs=[any_space] * len(out_shape),
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=56 << 20),
        interpret=interpret,
        # The served kernels' names with a suffix: profile classifiers that
        # match the served prefixes file these under the same rows.
        name=f"qwen4exp_hc_decode{'_combine' if prologue else ''}_cmp",
    )(*args)
    mixed = outs[0]
    injection = outs[1] if inject else None
    if prologue:
        return mixed, injection, outs[-1]
    return mixed, injection


@functools.partial(
    jax.jit,
    static_argnames=(
        "branches",
        "hidden",
        "eps",
        "interpret",
        "up_transposed",
        "single_pass_vreg",
        "mode",
        "opts",
    ),
)
def _hc_decode_mix_cmp_block_dma(
    x,
    weight,
    down,
    up,
    inject_weight,
    block,
    prev_injection,
    *,
    branches,
    hidden,
    eps,
    interpret,
    up_transposed,
    single_pass_vreg=False,
    mode,
    opts,
):
    tokens, width = x.shape
    lowrank = down.shape[0]
    if (block is None) != (prev_injection is None):
        raise ValueError(
            "HC decode combine prologue requires both block and prev_injection"
        )
    prologue = block is not None
    inject = inject_weight is not None
    down_rows = -(-(lowrank + (branches if inject else 0)) // LANES) * LANES
    up_shape = (lowrank, width) if up_transposed else (width, lowrank)
    if (
        not cmp_applies(tokens)
        or width != branches * hidden
        or hidden % CHUNK
        or weight.shape != (width,)
        or down.shape != (lowrank, width)
        or up.shape != up_shape
        or (inject and inject_weight.shape != (branches, width))
        or (prologue and block.shape != (tokens, hidden))
        or (prologue and prev_injection.shape != (tokens, branches))
        or (prologue and prev_injection.dtype != jnp.float32)
        or any(
            a.dtype != jnp.bfloat16
            for a in (x, weight, down, up)
            + ((inject_weight,) if inject else ())
            + ((block,) if prologue else ())
        )
    ):
        raise ValueError("HC decode mix (cmp) requires BF16 16-row pieces")

    opts_map = dict(opts)
    overlap = bool(opts_map.get("overlap", True))
    nblocks = 2 if (overlap and tokens >= 128 and tokens % (2 * PIECE) == 0) else 1
    block_rows = tokens // nblocks
    piece_rows = 64 if block_rows % 64 == 0 else (32 if block_rows % 32 == 0 else PIECE)
    chunk = 512 if hidden % 512 == 0 else CHUNK
    w_rows = 8

    any_space = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    n_in = (3 if prologue else 1) + (4 if inject else 3)
    out_shape = [jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)]
    if inject:
        out_shape.append(jax.ShapeDtypeStruct((tokens, branches), jnp.float32))
    if prologue:
        out_shape.append(jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16))
    scratch = [
        pltpu.VMEM((tokens, width), jnp.bfloat16),  # res_vm (rows in, h)
        pltpu.VMEM((width,), jnp.bfloat16),  # w_vm
        pltpu.VMEM((w_rows, width), jnp.float32),  # w1_vm
        pltpu.VMEM((down_rows, width), jnp.bfloat16),  # dn_vm [down; inject]
        pltpu.VMEM(up_shape, jnp.bfloat16),  # up_vm
        pltpu.VMEM((tokens, width), jnp.bfloat16),  # xn_vm
        pltpu.VMEM((tokens, down_rows), jnp.float32),  # y_vm
    ]
    if not single_pass_vreg:
        scratch.append(pltpu.VMEM((block_rows, hidden), jnp.float32))  # acc_vm
    scratch.append(pltpu.VMEM((tokens, hidden), jnp.bfloat16))  # mixed_vm
    if prologue:
        scratch += [
            pltpu.VMEM((tokens, hidden), jnp.bfloat16),  # blk_vm
            pltpu.VMEM((tokens, branches), jnp.float32),  # pinj_vm
            pltpu.VMEM((tokens, branches * LANES), jnp.float32),  # pcol_vm
        ]
    if inject:
        scratch.append(pltpu.VMEM((tokens, branches), jnp.float32))  # injo_vm
    scratch.append(pltpu.SemaphoreType.DMA((4 * nblocks + 6,)))
    args = [x, block, prev_injection] if prologue else [x]
    args += [weight, down, up] + ([inject_weight] if inject else [])
    outs = pl.pallas_call(
        functools.partial(
            _kernel_block_dma,
            tokens=tokens,
            branches=branches,
            hidden=hidden,
            lowrank=lowrank,
            eps=eps,
            prologue=prologue,
            inject=inject,
            up_transposed=up_transposed,
            nblocks=nblocks,
            piece_rows=piece_rows,
            chunk=chunk,
            mode=mode,
            single_pass_vreg=single_pass_vreg,
            **opts_map,
        ),
        in_specs=[any_space] * n_in,
        out_specs=[any_space] * len(out_shape),
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=56 << 20),
        interpret=interpret,
        # The served kernels' names with a suffix: profile classifiers that
        # match the served prefixes file these under the same rows.
        name=f"qwen4exp_hc_decode{'_combine' if prologue else ''}_cmp",
    )(*args)
    mixed = outs[0]
    injection = outs[1] if inject else None
    if prologue:
        return mixed, injection, outs[-1]
    return mixed, injection
