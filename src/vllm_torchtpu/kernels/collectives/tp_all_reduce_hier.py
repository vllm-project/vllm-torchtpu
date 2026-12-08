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

Mode "full_i8" runs mode full's protocol with int8 chip-to-chip legs (one f32
absmax scale per row group and lane, as tp_all_reduce_rh's int8 modes): its 2
ICI hops against the recursive-halving kernel's 4 make it the faster int8
all-reduce on small decode buckets.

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

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat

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
_PEERS = (3, 1, 2)
# The call's duration as XLA should see it, fitted on served tpu7x decode
# captures of bf16[m, 6144] in mode full (fastest core: 15.2 us at 48 rows,
# 22.8 us at 96); a scheduling hint for other shapes and mode ag.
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
    index = {(tuple(d.coords[:2]), int(d.core_on_chip)): i for i, d in enumerate(devices)}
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


MODES = ("ag", "full", "full_i8")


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
def _call(m: int, h: int, full: bool):
    w = h // _N  # one owned chunk
    # Mode full sends whole chunks: its all-gather was no faster in parts.
    parts = 1 if full else _parts(w)
    wp = w // parts

    def kernel(rank_ref, tab_ref, x_ref, out_ref, sib_in, rs_in, red,
               d2d_send, d2d_recv, rs_send, rs_recv, ag_send, ag_recv,
               fwd_send, fwd_recv):
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        pos = tab_ref[POS, me]
        core = tab_ref[CORE, me]

        def peer(mask):  # same core index, chip position pos ^ mask
            return tab_ref[AT + jnp.bitwise_xor(pos, mask), me]

        def col(ref, k, p=None):  # chunk k, or its column part p
            if p is None:
                return ref.at[:, pl.ds(pl.multiple_of(k * w, w), w)]
            return ref.at[:, pl.ds(pl.multiple_of(k * w + p * wp, wp), wp)]

        def part(ref, p):  # column part p of an [m, w] buffer
            return ref.at[:, pl.ds(p * wp, wp)]

        barrier = pltpu.get_barrier_semaphore()
        if full:
            # Barrier with the 4 cores this one writes to (the relation is
            # symmetric). The sibling signals _CHIPS and each peer 1, so a
            # count of _CHIPS means the sibling is here: step 1 starts before
            # the peers have arrived, and the peers are waited for after it.
            pl.semaphore_signal(barrier, inc=_CHIPS, device_id=(sib,),
                                device_id_type=_MESH)
            for mask in _PEERS:
                pl.semaphore_signal(barrier, inc=1, device_id=(peer(mask),),
                                    device_id_type=_MESH)
            pl.semaphore_wait(barrier, _CHIPS)
        else:
            for d in range(_N):
                pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
            pl.semaphore_wait(barrier, _N)

        sends = []
        mine = col(out_ref, _owner_chunk(tab_ref, me, full))

        def all_gather(p):
            # 3. ICI all-gather of part p of the owned chunk to the same-index
            # cores, plus its copy to the sibling.
            for mask in _PEERS:
                c = pltpu.make_async_remote_copy(
                    part(red, p), part(mine, p), ag_send.at[p, mask],
                    ag_recv.at[p, pos], device_id=(peer(mask),), device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
            c = pltpu.make_async_remote_copy(
                part(red, p), part(mine, p), ag_send.at[p, 0], fwd_recv.at[p, pos],
                device_id=(sib,), device_id_type=_MESH,
            )
            c.start()
            sends.append(c)

        if full:
            other = 1 - core
            # 1. d2d reduce-scatter of the column halves, quarter by quarter in
            # the order step 2 sends them (the sibling has the same chip
            # position, so the same order).
            order = (*_PEERS, 0)
            for i, mask in enumerate(order):
                t = jnp.bitwise_xor(pos, mask)
                c = pltpu.make_async_remote_copy(
                    col(x_ref, other * _CHIPS + t), sib_in.at[t], d2d_send.at[i],
                    d2d_recv.at[t], device_id=(sib,), device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
            pl.semaphore_wait(barrier, _CHIPS - 1)
            # 2. ICI reduce-scatter among the same-index cores: each quarter's
            # pair sum (f32, rounded to bf16) goes to its owner as soon as the
            # sibling's quarter lands. It is staged in out_ref: a peer's
            # step-3 chunk lands on the quarter this core sent to that peer,
            # which the peer has received before it sends.
            for mask in order:
                t = jnp.bitwise_xor(pos, mask)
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
                    col(out_ref, k), rs_in.at[pos], rs_send.at[0, mask],
                    rs_recv.at[0, pos], device_id=(peer(mask),), device_id_type=_MESH,
                )
                c.start()
                sends.append(c)
            for mask in _PEERS:
                s = jnp.bitwise_xor(pos, mask)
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
                        col(x_ref, t, p), part(rs_in.at[me], p), rs_send.at[p, step],
                        rs_recv.at[p, me], device_id=(t,), device_id_type=_MESH,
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
        for mask in _PEERS:
            s = jnp.bitwise_xor(pos, mask)
            for p in range(parts):
                got = col(out_ref, _owner_chunk(tab_ref, tab_ref[AT + s, me], full), p)
                pltpu.make_async_copy(got, got, ag_recv.at[p, s]).wait_recv()
                c = pltpu.make_async_remote_copy(
                    got, got, fwd_send.at[p, mask], fwd_recv.at[p, s], device_id=(sib,),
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
        cost_estimate=_cost_estimate(view),
        name=f"tp_all_reduce_hier_{'full' if full else 'ag'}-m_{m}-h_{h}",
    )


# Mode full_i8: scale rows a [m, w] payload chunk carries (one f32 tile).
_QS_TILE = 8


def q_scale_rows(m: int) -> int:
    """Row groups of mode full_i8's int8 payload: the most groups <= _QS_TILE
    of whole f32 row tiles (64 rows: 8 groups of 8; 96: 6 of 16)."""
    g = m // 8
    return next(s for s in range(min(_QS_TILE, g), 0, -1) if g % s == 0)


def q_supported(m: int, h: int) -> bool:
    """Whether mode full_i8 runs on x's own [m, h] layout: whole int8 row
    tiles and 8 lane-aligned column chunks."""
    return m > 0 and m % 32 == 0 and h % (_N * _LANES) == 0


def quantize(v: jax.Array, s: int) -> tuple[jax.Array, jax.Array]:
    """f32 [m, n] -> int8 [m, n], f32 scales [s, n]: one absmax scale per
    (m / s rows, lane), q = floor(v * 127 / absmax + 1/2) (the rounding of
    tp_all_reduce_rh's int8 modes)."""
    m, n = v.shape
    v3 = v.reshape(s, m // s, n)
    amax = jnp.max(jnp.abs(v3), axis=1)
    inv = jnp.where(amax > 0, F32(127.0) / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.clip(jnp.floor(v3 * inv[:, None, :] + 0.5), -127.0, 127.0)
    return q.reshape(m, n).astype(jnp.int32).astype(jnp.int8), amax * F32(1.0 / 127.0)


def dequantize(q: jax.Array, sc: jax.Array) -> jax.Array:
    """int8 [m, n], f32 [s, n] -> f32 [m, n]."""
    m, n = q.shape
    s = sc.shape[0]
    qf = q.astype(jnp.int32).astype(F32).reshape(s, m // s, n)
    return (qf * sc[:, None, :]).reshape(m, n)


@functools.cache
def _call_q(m: int, h: int):
    """Mode full_i8: mode full's protocol with the two chip-to-chip legs in
    int8 (one f32 absmax scale per (m / q_scale_rows(m) rows, lane), carried
    bitcast in the payload's last rows, so a message is one DMA). Each
    quarter's pair sum (f32) is quantized once by its sender; the owner adds
    the dequantized peer partials to its own pair sum as they arrive (f32),
    quantizes the total once, and every core (the owner too) dequantizes those
    bytes, so all 8 cores get the same bits. The d2d legs stay bf16."""
    w = h // _N
    S = q_scale_rows(m)
    QB = _QS_TILE * 4  # int8 rows that carry the f32 scale tile

    def kernel(rank_ref, tab_ref, x_ref, out_ref, sib_in, own_pair, sc_tmp, snd, rs,
               red, ag, d2d_send, d2d_recv, rs_send, rs_recv, ag_send, ag_recv,
               fwd_send, fwd_recv):
        me = rank_ref[0]
        sib = tab_ref[SIB, me]
        pos = tab_ref[POS, me]
        core = tab_ref[CORE, me]
        other = 1 - core

        def peer(mask):
            return tab_ref[AT + jnp.bitwise_xor(pos, mask), me]

        def col(ref, k):
            return ref.at[:, pl.ds(pl.multiple_of(k * w, w), w)]

        def remote(src, dst, ssem, rsem, dev):
            c = pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=(dev,),
                                             device_id_type=_MESH)
            c.start()
            return c

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait_recv()

        def put_q(v, msg):  # msg: int8 [m + QB, w]
            q, sc = quantize(v, S)
            msg[pl.ds(0, m), :] = q
            sc_tmp[pl.ds(0, S), :] = sc
            msg[pl.ds(m, QB), :] = pltpu.bitcast(sc_tmp[...], jnp.int8)

        def get_q(msg):
            sc = pltpu.bitcast(msg[pl.ds(m, QB), :], F32)
            return dequantize(msg[pl.ds(0, m), :], sc[:S])

        barrier = pltpu.get_barrier_semaphore()
        # As mode full: a count of _CHIPS means the sibling is here.
        pl.semaphore_signal(barrier, inc=_CHIPS, device_id=(sib,), device_id_type=_MESH)
        for mask in _PEERS:
            pl.semaphore_signal(barrier, inc=1, device_id=(peer(mask),),
                                device_id_type=_MESH)
        pl.semaphore_wait(barrier, _CHIPS)
        sc_tmp[...] = jnp.zeros(sc_tmp.shape, F32)

        sends = []
        order = (*_PEERS, 0)
        # 1. d2d reduce-scatter (bf16), quarter by quarter in step 2's order.
        for i, mask in enumerate(order):
            t = jnp.bitwise_xor(pos, mask)
            sends.append(remote(col(x_ref, other * _CHIPS + t), sib_in.at[t],
                                d2d_send.at[i], d2d_recv.at[t], sib))
        pl.semaphore_wait(barrier, _CHIPS - 1)
        # 2. ICI reduce-scatter in int8: quarter t's pair sum to chip t's core.
        for mask in order:
            t = jnp.bitwise_xor(pos, mask)
            wait(sib_in.at[t], d2d_recv.at[t])
            k = core * _CHIPS + t
            pair = (x_ref[:, pl.ds(pl.multiple_of(k * w, w), w)].astype(F32)
                    + sib_in[t].astype(F32))
            if mask == 0:
                own_pair[...] = pair
                continue
            put_q(pair, snd.at[t])
            sends.append(remote(snd.at[t], rs.at[pos], rs_send.at[t], rs_recv.at[pos],
                                peer(mask)))
        # Peers send in the same order, so their partials arrive in _PEERS order.
        for mask in _PEERS:
            s = jnp.bitwise_xor(pos, mask)
            wait(rs.at[s], rs_recv.at[s])
            own_pair[...] += get_q(rs.at[s])
        put_q(own_pair[...], red)
        # 3. ICI all-gather (int8) to the same-index cores, then bf16 to the sibling.
        for mask in _PEERS:
            sends.append(remote(red, ag.at[pos], ag_send.at[mask], ag_recv.at[pos],
                                peer(mask)))
        mine = col(out_ref, core * _CHIPS + pos)
        mine[...] = get_q(red).astype(BF16)
        sends.append(remote(mine, mine, ag_send.at[0], fwd_recv.at[pos], sib))
        # 4. Dequantize what arrives and forward it (bf16) to the sibling.
        for mask in _PEERS:
            s = jnp.bitwise_xor(pos, mask)
            wait(ag.at[s], ag_recv.at[s])
            got = col(out_ref, core * _CHIPS + s)
            got[...] = get_q(ag.at[s]).astype(BF16)
            sends.append(remote(got, got, fwd_send.at[mask], fwd_recv.at[s], sib))
        for q in range(_CHIPS):
            got = col(out_ref, other * _CHIPS + q)
            wait(got, fwd_recv.at[q])
        for c in sends:
            c.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view = m * h * jnp.dtype(BF16).itemsize
    I8 = jnp.int8
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((_CHIPS, m, w), BF16),  # sib_in
                pltpu.VMEM((m, w), F32),  # own_pair (then the chunk total)
                pltpu.VMEM((_QS_TILE, w), F32),  # sc_tmp
                pltpu.VMEM((_CHIPS, m + QB, w), I8),  # snd
                pltpu.VMEM((_CHIPS, m + QB, w), I8),  # rs
                pltpu.VMEM((m + QB, w), I8),  # red
                pltpu.VMEM((_CHIPS, m + QB, w), I8),  # ag
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # d2d_send
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # d2d_recv
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # rs_send
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # rs_recv
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # ag_send
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # ag_recv
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # fwd_send
                pltpu.SemaphoreType.DMA((_CHIPS,)),  # fwd_recv
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=5 * view + (2 << 20)
        ),
        cost_estimate=_cost_estimate(view // 2),
        name=f"tp_all_reduce_hier_full_i8-m_{m}-h_{h}",
    )


def all_reduce(
    x: jax.Array, rank: jax.Array, tab: np.ndarray, direct_rows: int = 0,
    mode: str = "ag",
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the 8 cores; call under shard_map
    over the 1-D mesh whose order `tab` (layout_table) describes. rank (int32,
    one element) is this device's mesh index. Layout as tp_all_reduce: x's
    own [rows, hidden] when direct_rows divides rows, else the [16, w] view.
    mode "ag": flat reduce-scatter (bits of tp_all_reduce), two-level
    all-gather; "full": both legs two-level (pair sums rounded to bf16);
    "full_i8": "full" with int8 chip-to-chip legs, on x's own layout
    (q_supported)."""
    if mode not in MODES:
        raise ValueError(f"tp_all_reduce_hier mode {mode!r} not in {MODES}")
    rows, hidden = x.shape
    r = rank.reshape(1).astype(jnp.int32)
    t = jnp.asarray(tab)
    if mode == "full_i8":
        if not q_supported(rows, hidden):
            raise ValueError(f"tp_all_reduce_hier full_i8: unsupported shape {x.shape}")
        return _call_q(rows, hidden)(r, t, x)
    full = mode == "full"
    if flat.direct_ok(rows, hidden, _N, direct_rows):
        return _call(rows, hidden, full)(r, t, x)
    padded, m, w = flat.view_shape(rows, hidden, _N)
    xp = jnp.pad(x, ((0, padded - rows), (0, 0))) if padded != rows else x
    out = _call(m, w, full)(r, t, xp.reshape(m, w))
    return lax.optimization_barrier(out.reshape(padded, hidden)[:rows])
