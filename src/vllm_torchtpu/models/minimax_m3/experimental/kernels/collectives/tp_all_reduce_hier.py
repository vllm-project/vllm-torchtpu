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
"""Two-level all-reduce of a small bf16 tensor over the 8 TensorCores of a
tpu7x 2x2x1 (4 chips x 2 cores), in one Pallas call
(TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS).

tp_all_reduce.py sends every core's column chunks straight to the 7 other
cores: each chip puts 2 x 6 chunks on its ICI links in the reduce-scatter and
again in the all-gather, because the two cores of a chip send their own copies
to both cores of every other chip. Here the two cores of a chip first combine
over the on-package link, so each chip puts half of those bytes on ICI:

1. d2d reduce-scatter: core c keeps column half c and sends the other half to
   its sibling; the pair sum (f32, rounded to bf16) of half c stays on core c.
2. ICI reduce-scatter: the 4 cores with core index c (one per chip) split half
   c in 4 quarters; chip p owns quarter p. Each sends 3 quarters, one per
   peer, and sums the 4 pair sums of its quarter in chip order (f32, one
   rounding to bf16). Step 1 goes quarter by quarter in the order step 2
   sends them, so each quarter's pair sum leaves as soon as it is formed.
3. ICI all-gather: the owned chunk goes to the 3 peers and to the sibling.
4. d2d all-gather: each core forwards the 3 chunks it received in step 3 to
   its sibling, which then holds all 8.

Each output chunk is reduced once, by its owner, and copied unchanged to every
core, so all 8 cores get the same bits. Numerics differ from tp_all_reduce
(f32 sum of the 8 partials in rank order, one rounding): the pair sums are
rounded to bf16 before the ICI leg, so a chunk is rounded twice. That is the
rounding of a bf16 tree reduction (as XLA's all-reduce does it), not of a
quantized payload.

Mode "ag" moves each owned chunk in two column parts (when they are whole lane
tiles): part 0 is summed, all-gathered and forwarded while part 1 is still
arriving. Every element is summed the same way, so the bits do not change.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.experimental import envs
from vllm_torchtpu.models.minimax_m3.experimental.kernels.collectives import (
    tp_all_reduce as flat,
)

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = flat.COLLECTIVE_ID
_MESH = pl.DeviceIdType.MESH
_N = 8
_CHIPS = 4
_LANES = 128
# Most column parts an owned chunk is pipelined in (reduce-scatter -> sum ->
# all-gather -> forward per part).
_PARTS = 2
# The 3 other chips as XOR masks of the chip position (chips in sorted (x, y)
# order): the diagonal chip first, then the two neighbours. Starting the
# diagonal transfers first measured 0.3 us faster per call than pos + 1, 2, 3.
# Used with the early d2d start (TPU_TP_PALLAS_ALL_REDUCE_HIER_EARLY_D2D);
# without it the peers are pos + 1, 2, 3.
_PEERS = (3, 1, 2)
# The call's duration as XLA should see it, fitted on served tpu7x decode
# captures of bf16[m, 6144] in mode full (fastest core: 15.2 us at 48 rows,
# 22.8 us at 96); a scheduling hint for other shapes and mode ag. Attached
# only under TPU_TP_PALLAS_ALL_REDUCE_HIER_COST_ESTIMATE.
_EST_FIXED_US = 8.0
_EST_US_PER_MIB = 12.5
# tpu7x bf16 MXU rate per TensorCore, the rate XLA converts flops to time at.
_PEAK_FLOPS_PER_US = 1.155e9
# Rows of the layout table: sibling core, chip position, core index, then the
# core with this core's index on chip position 0..3.
SIB, POS, CORE, AT = 0, 1, 2, 3
_TAB_ROWS = AT + _CHIPS


def layout_table(devices) -> np.ndarray:
    """int32 [7, 8] over the mesh order from devices with `.coords` and
    `.core_on_chip` (e.g. pallas_all_reduce._ChipCore): SIB, POS, CORE, and
    AT + q = the mesh index of the core with the same core index on chip q.
    Chips are numbered in sorted (x, y) order."""
    if len(devices) != _N:
        raise ValueError(f"tp_all_reduce_hier needs 8 TensorCores, got {len(devices)}")
    chips = sorted({tuple(d.coords[:2]) for d in devices})
    if len(chips) != _CHIPS or {d.core_on_chip for d in devices} != {0, 1}:
        raise ValueError(f"tp_all_reduce_hier needs 4 chips x 2 cores: {chips}")
    index = {
        (tuple(d.coords[:2]), int(d.core_on_chip)): i for i, d in enumerate(devices)
    }
    if len(index) != _N:
        raise ValueError("tp_all_reduce_hier: two mesh entries on one core")
    tab = np.zeros((_TAB_ROWS, _N), np.int32)
    for i, d in enumerate(devices):
        chip, core = tuple(d.coords[:2]), int(d.core_on_chip)
        tab[SIB, i] = index[(chip, 1 - core)]
        tab[POS, i] = chips.index(chip)
        tab[CORE, i] = core
        for q in range(_CHIPS):
            tab[AT + q, i] = index[(chips[q], core)]
    return tab


def supported(m: int, h: int) -> bool:
    """Whether a [m, h] bf16 kernel layout splits into 8 lane-aligned
    column chunks with whole bf16 tiles."""
    return h % (_N * _LANES) == 0 and m % 8 == 0


MODES = ("ag", "full")


def _owner_chunk(tab_ref, i, full: bool):
    """Column chunk (of 8) that mesh index i reduces and broadcasts."""
    if full:
        return tab_ref[CORE, i] * _CHIPS + tab_ref[POS, i]
    return i


def _parts(w: int) -> int:
    """Column parts each owned chunk of width w is pipelined in: as many as
    _PARTS while every part stays whole lane tiles."""
    return next(p for p in range(_PARTS, 0, -1) if w % (p * _LANES) == 0)


def _cost_estimate(view_bytes: int) -> pl.CostEstimate:
    """The call's expected duration, stated as flops: XLA times a custom call
    by its flops alone (bytes_accessed and remote_bytes_transferred left the
    schedule unchanged in a deviceless tpu7x compile). Without it the call
    looks free, and memory-space assignment drops weight prefetches that would
    overlap it (96 rows: the next layer's QKV weight read from HBM).
    bytes_accessed (input and output) is kept for cost analyses that read it."""
    us = _EST_FIXED_US + _EST_US_PER_MIB * view_bytes / (1 << 20)
    return pl.CostEstimate(
        flops=int(us * _PEAK_FLOPS_PER_US),
        transcendentals=0,
        bytes_accessed=2 * view_bytes,
    )


@functools.cache
def _call(
    m: int, h: int, full: bool, early_d2d: bool = False, cost_estimate: bool = False
):
    w = h // _N  # one owned chunk
    # Mode full sends whole chunks: its all-gather was no faster in parts.
    parts = 1 if full else _parts(w)
    wp = w // parts

    def kernel(
        rank_ref,
        tab_ref,
        x_ref,
        out_ref,
        sib_in,
        rs_in,
        red,
        d2d_send,
        d2d_recv,
        rs_send,
        rs_recv,
        ag_send,
        ag_recv,
        fwd_send,
        fwd_recv,
    ):
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        pos = tab_ref[POS, me]
        core = tab_ref[CORE, me]

        # Peer keys 1..3 name the chip this core sends to (to) and the chip
        # whose data arrives under the same key (frm): pos ^ key with
        # early_d2d (symmetric), else pos + key and pos - key.
        peers = _PEERS if early_d2d else tuple(range(1, _CHIPS))

        def to(k):
            if early_d2d:
                return jnp.bitwise_xor(pos, k)
            return lax.rem(pos + k, _CHIPS)

        def frm(k):
            if early_d2d:
                return jnp.bitwise_xor(pos, k)
            return lax.rem(pos + _CHIPS - k, _CHIPS)

        def peer(k):  # same core index, chip position to(k)
            return tab_ref[AT + to(k), me]

        def col(ref, k, p=None):  # chunk k, or its column part p
            if p is None:
                return ref.at[:, pl.ds(pl.multiple_of(k * w, w), w)]
            return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

        def part(ref, p):  # column part p of an [m, w] buffer
            return ref.at[:, pl.ds(p * wp, wp)]

        barrier = pltpu.get_barrier_semaphore()
        if full:
            # Barrier with the 4 cores this one writes to (the relation is
            # symmetric, so 4 signals arrive). With early_d2d the sibling
            # signals _CHIPS and each peer 1, so a count of _CHIPS means the
            # sibling is here: step 1 starts before the peers have arrived,
            # and the peers are waited for after it.
            pl.semaphore_signal(
                barrier,
                inc=_CHIPS if early_d2d else 1,
                device_id=(sib,),
                device_id_type=_MESH,
            )
            for mask in peers:
                pl.semaphore_signal(
                    barrier, inc=1, device_id=(peer(mask),), device_id_type=_MESH
                )
            pl.semaphore_wait(barrier, _CHIPS)
        else:
            for d in range(_N):
                pl.semaphore_signal(
                    barrier, inc=1, device_id=(d,), device_id_type=_MESH
                )
            pl.semaphore_wait(barrier, _N)

        sends = []
        mine = col(out_ref, _owner_chunk(tab_ref, me, full))

        def all_gather(p):
            # 3. ICI all-gather of part p of the owned chunk to the same-index
            # cores, plus its copy to the sibling.
            for mask in peers:
                c = pltpu.make_async_remote_copy(
                    part(red, p),
                    part(mine, p),
                    ag_send.at[p, mask],
                    ag_recv.at[p, pos],
                    device_id=(peer(mask),),
                    device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
            c = pltpu.make_async_remote_copy(
                part(red, p),
                part(mine, p),
                ag_send.at[p, 0],
                fwd_recv.at[p, pos],
                device_id=(sib,),
                device_id_type=_MESH,
            )
            c.start()
            sends.append(c)

        if full:
            other = 1 - core
            # 1. d2d reduce-scatter of the column halves, quarter by quarter in
            # the order step 2 sends them (the sibling has the same chip
            # position, so the same order).
            order = (*peers, 0)
            for i, mask in enumerate(order):
                t = to(mask)
                c = pltpu.make_async_remote_copy(
                    col(x_ref, other * _CHIPS + t),
                    sib_in.at[t],
                    d2d_send.at[i],
                    d2d_recv.at[t],
                    device_id=(sib,),
                    device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
            if early_d2d:
                pl.semaphore_wait(barrier, _CHIPS - 1)
            # 2. ICI reduce-scatter among the same-index cores: each quarter's
            # pair sum (f32, rounded to bf16) goes to its owner as soon as the
            # sibling's quarter lands. It is staged in out_ref: a peer's
            # step-3 chunk lands on the quarter this core sent to that peer,
            # which the peer has received before it sends.
            for mask in order:
                t = to(mask)
                got = sib_in.at[t]
                pltpu.make_async_copy(got, got, d2d_recv.at[t]).wait_recv()
                k = core * _CHIPS + t
                pair = (
                    x_ref[:, pl.ds(pl.multiple_of(k * w, w), w)].astype(F32)
                    + sib_in[t].astype(F32)
                ).astype(BF16)
                if mask == 0:
                    rs_in[pos] = pair
                    continue
                col(out_ref, k)[...] = pair
                c = pltpu.make_async_remote_copy(
                    col(out_ref, k),
                    rs_in.at[pos],
                    rs_send.at[0, mask],
                    rs_recv.at[0, pos],
                    device_id=(peer(mask),),
                    device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
            for mask in peers:
                s = frm(mask)
                got = rs_in.at[s]
                pltpu.make_async_copy(got, got, rs_recv.at[0, s]).wait_recv()
            # Sum of the 4 pair sums in chip order (f32, one rounding).
            acc = rs_in[0].astype(F32)
            for q in range(1, _CHIPS):
                acc = acc + rs_in[q].astype(F32)
            red[...] = acc.astype(BF16)
            mine[...] = red[...]
            for p in range(parts):
                all_gather(p)
        else:
            # 1-2. Flat reduce-scatter, as tp_all_reduce: chunk t to mesh index
            # t, in column parts so that part p is reduced and all-gathered
            # while the later parts are still in flight.
            for p in range(parts):
                for step in range(1, _N):
                    t = lax.rem(me + step, _N)
                    c = pltpu.make_async_remote_copy(
                        col(x_ref, t, p),
                        part(rs_in.at[me], p),
                        rs_send.at[p, step],
                        rs_recv.at[p, me],
                        device_id=(t,),
                        device_id_type=_MESH,
                    )
                    c.start()
                    sends.append(c)
            rs_in[me] = x_ref[:, pl.ds(pl.multiple_of(me * w, w), w)]
            for p in range(parts):
                for step in range(1, _N):
                    t = lax.rem(me + _N - step, _N)
                    got = part(rs_in.at[t], p)
                    pltpu.make_async_copy(got, got, rs_recv.at[p, t]).wait_recv()
                # f32 sum of the 8 slots in rank order, one rounding.
                acc = rs_in[0, :, pl.ds(p * wp, wp)].astype(F32)
                for q in range(1, _N):
                    acc = acc + rs_in[q, :, pl.ds(p * wp, wp)].astype(F32)
                part(red, p)[...] = acc.astype(BF16)
                part(mine, p)[...] = part(red, p)[...]
                all_gather(p)

        # 4. Forward each chunk part received in step 3 to the sibling.
        for mask in peers:
            s = frm(mask)
            for p in range(parts):
                got = col(out_ref, _owner_chunk(tab_ref, tab_ref[AT + s, me], full), p)
                pltpu.make_async_copy(got, got, ag_recv.at[p, s]).wait_recv()
                c = pltpu.make_async_remote_copy(
                    got,
                    got,
                    fwd_send.at[p, mask],
                    fwd_recv.at[p, s],
                    device_id=(sib,),
                    device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
        # The chunks of the sibling's same-index cores: its own and the 3 it
        # forwards.
        for q in range(_CHIPS):
            for p in range(parts):
                got = col(out_ref, _owner_chunk(tab_ref, tab_ref[AT + q, sib], full), p)
                pltpu.make_async_copy(got, got, fwd_recv.at[p, q]).wait_recv()
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view = m * h * jnp.dtype(BF16).itemsize
    slots = _CHIPS if full else _N
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((_CHIPS, m, w) if full else (8, _LANES), BF16),
                pltpu.VMEM((slots, m, w), BF16),
                pltpu.VMEM((m, w), BF16),
                pltpu.SemaphoreType.DMA((_CHIPS,)),
                pltpu.SemaphoreType.DMA((_CHIPS,)),
                pltpu.SemaphoreType.DMA((parts, _N)),
                pltpu.SemaphoreType.DMA((parts, _N)),
                *[pltpu.SemaphoreType.DMA((parts, _CHIPS)) for _ in range(4)],
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=4 * view + (1 << 20)
        ),
        cost_estimate=_cost_estimate(view) if cost_estimate else None,
        name=f"tp_all_reduce_hier_{'full' if full else 'ag'}-m_{m}-h_{h}",
    )


def all_reduce(
    x: jax.Array,
    rank: jax.Array,
    tab: np.ndarray,
    direct_rows: int = 0,
    mode: str = "ag",
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the 8 cores; call under shard_map
    over the 1-D mesh whose order `tab` (layout_table) describes. rank (int32,
    one element) is this device's mesh index. Layout as tp_all_reduce: x's
    own [rows, hidden] when direct_rows divides rows, else the [16, w] view.
    mode "ag": flat reduce-scatter (bits of tp_all_reduce), two-level
    all-gather; "full": both legs two-level (pair sums rounded to bf16)."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_hier mode {mode!r} not in {MODES}")
    full = mode == "full"
    # Two scheduling variants with the same output bits. early_d2d: XOR peer
    # order, with the sibling's d2d started before the peers arrive.
    # cost_est: a flops/bytes cost estimate for XLA's scheduler. The served
    # settings turn both on; the parser default and agentx-c4 leave them off.
    early_d2d = bool(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_EARLY_D2D)
    cost_est = bool(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_COST_ESTIMATE)
    rows, hidden = x.shape
    r = rank.reshape(1).astype(jnp.int32)
    t = jnp.asarray(tab)
    if flat.direct_ok(rows, hidden, _N, direct_rows):
        return _call(rows, hidden, full, early_d2d, cost_est)(r, t, x)
    padded, m, w = flat.view_shape(rows, hidden, _N)
    xp = jnp.pad(x, ((0, padded - rows), (0, 0))) if padded != rows else x
    out = _call(m, w, full, early_d2d, cost_est)(r, t, xp.reshape(m, w))
    return lax.optimization_barrier(out.reshape(padded, hidden)[:rows])
