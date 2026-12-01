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
"""Row all-gather of e4m3 activations fused with the e4m3 x e4m3 matmul that
consumes them, over the 8 TensorCores of a tpu7x 2x2x1.

Every rank holds its row shard q [R, K] (e4m3, rank r owns rows
[r R, (r + 1) R) of the step) and the gathered per-row f32 scales [8 R, 1];
the result is ``bf16(dot(gather(q), w) * scale * w_scale)`` [8 R, N] with the
rank's own weight block w [K, N]: the matmul of a sequence-parallel step's
all-gathered activations, without waiting for the whole gather.

Transfers (one fused Pallas call; each received row block gets its own place
in the gathered buffer, so no credits are needed):

1. ICI ring per core index: the cores with the same core index on the 4 chips
   form a ring (x, y, x, y links). The top half of each shard's rows travels
   clockwise and the bottom half counter-clockwise, 3 hops each, so both of
   a chip's links carry traffic in both directions every step.
2. d2d: each core sends its own shard to its sibling at the start and
   forwards every ring half to the sibling as soon as it lands (the
   on-package link is ~6x an ICI link).

The matmul runs on each row block as soon as it is in place (an
emit_pipeline over row tiles, the weight held in VMEM), so all but the last
blocks' matmuls hide under the ring transfers.
"""

import functools
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import qar_all_reduce as qar
from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs

BF16, F32, E4M3 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
# Same communication pattern (barrier over all 8 cores, sibling + ring
# neighbours) as qar_reduce_scatter.
COLLECTIVE_ID = qar.COLLECTIVE_ID
SIB, CW_NEXT, CW_PREV, POS, CORE, OWNER = qrs.SIB, qrs.CW_NEXT, qrs.CW_PREV, qrs.POS, qrs.CORE, qrs.OWNER
_MESH = pl.DeviceIdType.MESH
_N = 8
# e4m3 sublane tile: a half shard keeps whole (32, 128) tiles.
ROW_ALIGN = 64
_VMEM_LIMIT = 100 * 1024 * 1024
# Row pieces per half shard (0: auto) and ring sends in flight per direction
# (0: all of a step's pieces at once); see `_fused_call`. Auto pieces are 128
# rows (exos qkv N=1280, us: 8k 1/2/4/8 pieces 274.5/257.2/247.6/363.7, 4k
# 1/2/4 153.7/139.7/188.6; XLA 296 / 159).
PIECES = 0
WINDOW = 0
AUTO_PIECE_ROWS = 128


def layout_table(devices: Sequence) -> np.ndarray:
    """int32 [6, 8] over the mesh order (qar_reduce_scatter.layout_table)."""
    return qrs.layout_table(devices)


def applies(rows: int, k: int, n: int) -> bool:
    """Whether the fused call takes a shard of ``rows`` rows (else the caller
    gathers and multiplies with XLA)."""
    return rows % ROW_ALIGN == 0 and k % 128 == 0 and n % 128 == 0


def row_tile(half: int) -> int:
    for tm in (256, 128, 64, 32):
        if half % tm == 0:
            return tm
    raise ValueError(f"half shard {half} rows is not a multiple of 32")


def _tile(dim: int, choices) -> int:
    for t in choices:
        if dim % t == 0:
            return t
    raise ValueError(f"{dim} is not a multiple of 128")


def pieces_for(rows: int, pieces: int) -> int:
    """Row pieces per half shard of ``rows // 2`` rows: ``pieces`` (0: one
    piece per AUTO_PIECE_ROWS rows), lowered until every piece keeps whole
    32-row e4m3 tiles."""
    h2 = rows // 2
    p = max(1, h2 // AUTO_PIECE_ROWS) if pieces <= 0 else pieces
    while p > 1 and h2 % (p * 32):
        p -= 1
    return p


@functools.cache
def _fused_call(r: int, k: int, n: int, interpret=None, compute: bool = True,
                comm: bool = True, priority: int = 0, tiles=None, pieces: int = 1,
                window: int = 0, router_e: int = 0):
    """(rank [1], tab [6, 8], q [r, k] e4m3, scale [8 r, 1] f32, w [k, n] e4m3,
    w_scale [1, n] f32) -> (out [8 r, n] bf16, xg [8 r, k] e4m3).

    ``pieces``: each half shard travels the ring as that many row pieces, so
    the matmul of a piece starts while the next one is in flight and only the
    last pieces' matmul is left after the last transfer (the tail). ``window``:
    ring sends in flight per direction (0: every piece of a step at once).
    ``router_e`` > 0 (the FFN input of a MoE layer): one more input, the
    router weight wr [k, router_e] bf16, and two more outputs, the dequantized
    rows xb = bf16(f32(xg) * scale) [8 r, k] and the router logits
    dot(xb, wr) f32 [8 r, router_e], made per row tile like out."""
    h2 = r // 2
    npc = pieces_for(r, pieces)
    hp = h2 // npc
    nsend = 3 * npc  # ring sends per direction: own pieces + 2 forward steps
    win = nsend if window <= 0 else window
    # One dot per (row tile, column tile) over the whole contraction; the
    # widest column tile up to 1280 (exos 8k qkv, matmul-only: 256x256x1024
    # 280 us, 256x256xK 154, 256x640xK 144, 256x1280xK 125; XLA's dot 111).
    tm = row_tile(hp)
    tn = n if n <= 1280 else _tile(n, (1280, 1024, 768, 640, 512, 256, 128))
    tk = k
    if tiles is not None:
        tm, tn, tk = tiles
    align = int(np.gcd(hp, 256))

    def kernel(rank_ref, tab_ref, q_ref, s_ref, w_hbm, ws_ref, *refs):
        if router_e:
            (wr_ref, out, xg, xb, lg, w_vmem, w_sem, own_sem, ring_send, ring_recv,
             sib_send, sib_recv) = refs
        else:
            (out, xg, w_vmem, w_sem, own_sem, ring_send, ring_recv, sib_send,
             sib_recv) = refs
        me = rank_ref[0]
        core = tab_ref[CORE, me]
        pos = tab_ref[POS, me]
        sib = tab_ref[SIB, me]
        nxt = tab_ref[CW_NEXT, me]
        prv = tab_ref[CW_PREV, me]

        w_copy = pltpu.make_async_copy(w_hbm, w_vmem, w_sem)
        w_copy.start()

        barrier = pltpu.get_barrier_semaphore()
        for dv in range(_N):
            pl.semaphore_signal(barrier, 1, device_id=(dv,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, _N)

        def owner(p, c):
            return tab_ref[OWNER, lax.rem(p + 8, 4) * 2 + c]

        def remote(src, dst, ssem, rsem, dev):
            if not comm:  # matmuls only (microbenchmarks)
                return _NoCopy()
            return _Remote(pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=(dev,),
                                                        device_id_type=_MESH), priority)

        def piece_start(block, half, sub):
            return block * r + half * h2 + sub * hp

        def piece(block, half, sub):
            return pl.ds(pl.multiple_of(piece_start(block, half, sub), align), hp)

        def blocks(j, c):
            """(top-half block arriving clockwise, bottom-half block arriving
            counter-clockwise) at arrival ``j`` of core index ``c``."""
            step = j // npc
            return owner(pos - 1 - step, c), owner(pos + 1 + step, c)

        def ring(i, d, block, sub):
            """Ring send ``i`` (of nsend) in direction ``d`` (0 clockwise: top
            halves; 1 counter-clockwise: bottom halves). Send i < npc is the
            own piece i, send i >= npc forwards arrival i - npc. The receiving
            side builds the same descriptor (same semaphores)."""
            dst = xg.at[piece(block, d, sub)]
            src = q_ref.at[pl.ds(d * h2 + sub * hp, hp)] if i < npc else dst
            return remote(src, dst, ring_send.at[2 * i + d], ring_recv.at[2 * i + d],
                          nxt if d == 0 else prv)

        def ring_pair(i):
            sub = i % npc
            if i < npc:
                return ring(i, 0, me, sub), ring(i, 1, me, sub)
            b_cw, b_cc = blocks(i - npc, core)
            return ring(i, 0, b_cw, sub), ring(i, 1, b_cc, sub)

        def sib_fwd(j, b_cw, b_cc):
            """The pair of d2d forwards of arrival ``j``."""
            sub = j % npc
            return [remote(xg.at[piece(b, d, sub)], xg.at[piece(b, d, sub)],
                           sib_send.at[1 + 2 * j + d], sib_recv.at[1 + 2 * j + d], sib)
                    for d, b in ((0, b_cw), (1, b_cc))]

        def matmul(src, src_row, out_row, nrows):
            """out rows [out_row, out_row + nrows) from src rows starting at
            src_row (both multiples of tm)."""
            if not compute:  # transfers only (microbenchmarks)
                return
            r0 = src_row // tm
            o0 = out_row // tm

            def body(x_t, s_t, o_t, *extra):
                if router_e:
                    xb_t, lg_t = extra
                    xbf = (x_t[...].astype(F32) * s_t[...]).astype(BF16)
                    xb_t[...] = xbf
                    lg_t[...] = jnp.dot(xbf, wr_ref[...], preferred_element_type=F32)

                def n_tile(j, carry):
                    ns = pl.ds(pl.multiple_of(j * tn, tn), tn)

                    def k_tile(kk, acc):
                        ks = pl.ds(pl.multiple_of(kk * tk, tk), tk)
                        return acc + jnp.dot(x_t[:, ks], w_vmem[ks, ns],
                                             preferred_element_type=F32)

                    acc = lax.fori_loop(0, k // tk, k_tile, jnp.zeros((tm, tn), F32))
                    o_t[:, ns] = (acc * s_t[...] * ws_ref[:, ns]).astype(o_t.dtype)
                    return carry

                lax.fori_loop(0, n // tn, n_tile, 0)

            out_specs = [pl.BlockSpec((tm, n), lambda i: (o0 + i, 0))]
            outs_ = [out]
            if router_e:
                out_specs += [pl.BlockSpec((tm, k), lambda i: (o0 + i, 0)),
                              pl.BlockSpec((tm, router_e), lambda i: (o0 + i, 0))]
                outs_ += [xb, lg]
            pltpu.emit_pipeline(
                body,
                grid=(nrows // tm,),
                in_specs=[pl.BlockSpec((tm, k), lambda i: (r0 + i, 0)),
                          pl.BlockSpec((tm, 1), lambda i: (o0 + i, 0))],
                out_specs=out_specs,
            )(src, s_ref, *outs_)

        def matmul_pair(j, b_cw, b_cc):
            sub = j % npc
            for d, b in ((0, b_cw), (1, b_cc)):
                st = piece_start(b, d, sub)
                matmul(xg, st, st, hp)

        sends = []
        own_sib = remote(q_ref, xg.at[pl.ds(pl.multiple_of(me * r, align), r)],
                         sib_send.at[0], sib_recv.at[0], sib)
        own_sib.start()
        sends.append(own_sib)
        # Own rows into the gathered buffer too (the other consumers of the
        # gather read it; the matmul reads them from q_ref).
        own_local = pltpu.make_async_copy(
            q_ref, xg.at[pl.ds(pl.multiple_of(me * r, align), r)], own_sem)
        own_local.start()
        started = []

        def start_through(last):
            """Start the ring sends up to index ``last`` in order, each after
            the send ``win`` before it has left."""
            for i in range(len(started), min(last, nsend - 1) + 1):
                if i >= win:
                    for c in started[i - win]:
                        c.wait_send()
                pair = ring_pair(i)
                for c in pair:
                    c.start()
                started.append(pair)

        start_through(min(win, npc) - 1)
        w_copy.wait()
        matmul(q_ref, 0, me * r, r)

        for j in range(nsend):
            b_cw, b_cc = blocks(j, core)
            # Arrival j: the neighbours' send j (the same descriptors; a
            # wait reads only the destination and the receive semaphore).
            sub = j % npc
            ring(j, 0, b_cw, sub).wait_recv()
            ring(j, 1, b_cc, sub).wait_recv()
            fwd = sib_fwd(j, b_cw, b_cc)
            for c in fwd:
                c.start()
            sends += fwd
            # Sends whose data is here (own pieces, forwards of arrivals <= j)
            # and whose window slot has freed (our send j left about when
            # arrival j landed).
            start_through(j + min(win, npc))
            if j == 0:
                own_sib.wait_recv()  # the sibling's own shard
                matmul(xg, sib * r, sib * r, r)
            else:
                s_cw, s_cc = blocks(j - 1, 1 - core)
                for c in sib_fwd(j - 1, s_cw, s_cc):
                    c.wait_recv()
                matmul_pair(j - 1, s_cw, s_cc)
            matmul_pair(j, b_cw, b_cc)
        s_cw, s_cc = blocks(nsend - 1, 1 - core)
        for c in sib_fwd(nsend - 1, s_cw, s_cc):
            c.wait_recv()
        matmul_pair(nsend - 1, s_cw, s_cc)
        # Sends below len(started) - win were already waited (each send
        # semaphore is waited exactly once).
        for pair in started[max(0, len(started) - win):]:
            for c in pair:
                c.wait_send()
        for c in sends:
            c.wait_send()
        own_local.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    outs = (
        jax.ShapeDtypeStruct((_N * r, n), BF16),  # out
        jax.ShapeDtypeStruct((_N * r, k), E4M3),  # xg: the gathered rows
    )
    in_specs = [hbm, hbm, hbm, vmem]
    out_specs = [hbm, hbm]
    if router_e:
        outs += (jax.ShapeDtypeStruct((_N * r, k), BF16),  # xb: dequantized rows
                 jax.ShapeDtypeStruct((_N * r, router_e), F32))  # router logits
        in_specs.append(vmem)
        out_specs += [hbm, hbm]
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[
                pltpu.VMEM((k, n), E4M3),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2 * nsend,)), pltpu.SemaphoreType.DMA((2 * nsend,)),
                pltpu.SemaphoreType.DMA((1 + 2 * nsend,)),
                pltpu.SemaphoreType.DMA((1 + 2 * nsend,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID,
                                             vmem_limit_bytes=_VMEM_LIMIT),
        name=f"ag_matmul_e4m3-r_{r}-k_{k}-n_{n}-p_{npc}" + (f"-e_{router_e}" if router_e else ""),
        **kw,
    )


class _NoCopy:
    def start(self):
        pass

    def wait_recv(self):
        pass

    def wait_send(self):
        pass


class _Remote:
    """A remote copy descriptor started at a fixed DMA priority."""

    def __init__(self, copy, priority: int):
        self.copy, self.priority = copy, priority

    def start(self):
        if self.priority:
            self.copy.start(priority=self.priority)
        else:
            self.copy.start()

    def wait_recv(self):
        self.copy.wait_recv()

    def wait_send(self):
        self.copy.wait_send()


def _sib_in(remote, xg, rows, sib_send, sib_recv, sib, step, b_cw, b_cc):
    """Wait for the sibling's forwards of its ring step ``step``: the top half
    of block b_cw and the bottom half of b_cc (the sibling's core index)."""
    for slot, block, half in ((1 + 2 * step, b_cw, 0), (2 + 2 * step, b_cc, 1)):
        remote(xg.at[rows(block, half)], xg.at[rows(block, half)], sib_send.at[slot],
               sib_recv.at[slot], sib).wait_recv()


def ag_matmul(q: jax.Array, scale: jax.Array, w: jax.Array, w_scale: jax.Array,
              me: jax.Array, tab: np.ndarray, interpret=None, compute: bool = True,
              comm: bool = True, priority: int = 0, tiles=None, pieces: int | None = None,
              window: int | None = None, gathered: bool = False,
              router_w: jax.Array | None = None):
    """Fused call (TPU; ``interpret`` for CPU tests): q [R, K] e4m3 (this
    rank's rows), scale [8 R, 1] f32 (all rows, rank order), w [K, N] e4m3,
    w_scale [N] -> bf16 [8 R, N], and with ``gathered`` also the gathered e4m3
    rows [8 R, K] (for other consumers of the same gather). Call under
    shard_map over the 1-D mesh whose order ``tab`` describes. With
    ``router_w`` [K, E] bf16 (a MoE layer's FFN input) it returns
    (out, xg, xb, logits): also the dequantized rows bf16(f32(xg) * scale)
    [8 R, K] and their router logits dot(xb, router_w) f32 [8 R, E]."""
    r, k = q.shape
    n = w.shape[1]
    if not applies(r, k, n):
        raise ValueError(f"ag_matmul_e4m3: shard [{r}, {k}] x [{k}, {n}] not tiled")
    rank = me.reshape(1).astype(jnp.int32)
    ws = w_scale.reshape(1, n).astype(F32)
    e = 0 if router_w is None else router_w.shape[1]
    call = _fused_call(r, k, n, interpret, compute, comm, priority, tiles,
                       PIECES if pieces is None else pieces,
                       WINDOW if window is None else window, e)
    if e:
        return call(rank, jnp.asarray(tab), q, scale.astype(F32), w, ws,
                    router_w.astype(BF16))
    out, xg = call(rank, jnp.asarray(tab), q, scale.astype(F32), w, ws)
    return (out, xg) if gathered else out


def ag_matmul_ref(q: jax.Array, scale: jax.Array, w: jax.Array, w_scale: jax.Array,
                  axis: str) -> jax.Array:
    """XLA reference under the same shard_map: all-gather, then the dot of
    quant._e4m3_rows_matmul."""
    qg = lax.all_gather(q, axis, tiled=True)
    acc = lax.dot(qg, w, preferred_element_type=F32)
    return (acc * scale.astype(F32) * w_scale.reshape(1, -1).astype(F32)).astype(BF16)
