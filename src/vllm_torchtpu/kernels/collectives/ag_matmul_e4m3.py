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


@functools.cache
def _fused_call(r: int, k: int, n: int, interpret=None, compute: bool = True,
                comm: bool = True, priority: int = 0, tiles=None):
    """(rank [1], tab [6, 8], q [r, k] e4m3, scale [8 r, 1] f32, w [k, n] e4m3,
    w_scale [1, n] f32) -> out [8 r, n] bf16 (first output)."""
    h2 = r // 2
    # One dot per (row tile, column tile) over the whole contraction; the
    # widest column tile up to 1280 (exos 8k qkv, matmul-only: 256x256x1024
    # 280 us, 256x256xK 154, 256x640xK 144, 256x1280xK 125; XLA's dot 111).
    tm = row_tile(h2)
    tn = n if n <= 1280 else _tile(n, (1280, 1024, 768, 640, 512, 256, 128))
    tk = k
    if tiles is not None:
        tm, tn, tk = tiles

    def kernel(rank_ref, tab_ref, q_ref, s_ref, w_hbm, ws_ref, out, xg, w_vmem,
               w_sem, ring_send, ring_recv, sib_send, sib_recv):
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

        def rows(block, half):
            """Row slice of block ``block``: half 0 / 1 (h2 rows) or 2 (all)."""
            start = block * r + (h2 if half == 1 else 0)
            return pl.ds(pl.multiple_of(start, ROW_ALIGN), r if half == 2 else h2)

        sends = []
        # Own shard: to the sibling whole, to the ring neighbours by halves
        # (top clockwise, bottom counter-clockwise).
        own_sib = remote(q_ref, xg.at[rows(me, 2)], sib_send.at[0], sib_recv.at[0], sib)
        own_cw = remote(q_ref.at[pl.ds(0, h2)], xg.at[rows(me, 0)], ring_send.at[0],
                        ring_recv.at[0], nxt)
        own_cc = remote(q_ref.at[pl.ds(h2, h2)], xg.at[rows(me, 1)], ring_send.at[1],
                        ring_recv.at[1], prv)
        for c in (own_cw, own_cc, own_sib):
            c.start()
        sends += [own_cw, own_cc, own_sib]

        w_copy.wait()

        def matmul(src, src_row0, block, half):
            """out rows of (block, half) from src rows starting at row tile
            src_row0."""
            if not compute:  # transfers only (microbenchmarks)
                return
            nrows = r if half == 2 else h2
            out_row0 = block * (r // tm) + (h2 // tm if half == 1 else 0)

            def body(x_t, s_t, o_t):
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

            pltpu.emit_pipeline(
                body,
                grid=(nrows // tm,),
                in_specs=[pl.BlockSpec((tm, k), lambda i: (src_row0 + i, 0)),
                          pl.BlockSpec((tm, 1), lambda i: (out_row0 + i, 0))],
                out_specs=[pl.BlockSpec((tm, n), lambda i: (out_row0 + i, 0))],
            )(src, s_ref, out)

        matmul(q_ref, 0, me, 2)

        for step in range(3):
            b_cw = owner(pos - 1 - step, core)  # top half arriving clockwise
            b_cc = owner(pos + 1 + step, core)  # bottom half counter-clockwise
            # The descriptors below share their receive semaphores with the
            # neighbours' matching sends (same program on every core).
            in_cw = remote(xg.at[rows(b_cw, 0)], xg.at[rows(b_cw, 0)],
                           ring_send.at[2 * step], ring_recv.at[2 * step], nxt)
            in_cc = remote(xg.at[rows(b_cc, 1)], xg.at[rows(b_cc, 1)],
                           ring_send.at[2 * step + 1], ring_recv.at[2 * step + 1], prv)
            in_cw.wait_recv()
            in_cc.wait_recv()
            fwd = []
            if step < 2:
                fwd += [remote(xg.at[rows(b_cw, 0)], xg.at[rows(b_cw, 0)],
                               ring_send.at[2 * step + 2], ring_recv.at[2 * step + 2], nxt),
                        remote(xg.at[rows(b_cc, 1)], xg.at[rows(b_cc, 1)],
                               ring_send.at[2 * step + 3], ring_recv.at[2 * step + 3], prv)]
            fwd += [remote(xg.at[rows(b_cw, 0)], xg.at[rows(b_cw, 0)],
                           sib_send.at[1 + 2 * step], sib_recv.at[1 + 2 * step], sib),
                    remote(xg.at[rows(b_cc, 1)], xg.at[rows(b_cc, 1)],
                           sib_send.at[2 + 2 * step], sib_recv.at[2 + 2 * step], sib)]
            for c in fwd:
                c.start()
            sends += fwd
            if step == 0:
                # The sibling's own shard (sent at the start).
                own_sib.wait_recv()
                matmul(xg, sib * (r // tm), sib, 2)
            else:
                # The sibling's forwards of the previous step.
                ps_cw = owner(pos - step, 1 - core)
                ps_cc = owner(pos + step, 1 - core)
                _sib_in(remote, xg, rows, sib_send, sib_recv, sib, step - 1, ps_cw, ps_cc)
                matmul(xg, ps_cw * (r // tm), ps_cw, 0)
                matmul(xg, ps_cc * (r // tm) + h2 // tm, ps_cc, 1)
            matmul(xg, b_cw * (r // tm), b_cw, 0)
            matmul(xg, b_cc * (r // tm) + h2 // tm, b_cc, 1)
        ps_cw = owner(pos - 3, 1 - core)
        ps_cc = owner(pos + 3, 1 - core)
        _sib_in(remote, xg, rows, sib_send, sib_recv, sib, 2, ps_cw, ps_cc)
        matmul(xg, ps_cw * (r // tm), ps_cw, 0)
        matmul(xg, ps_cc * (r // tm) + h2 // tm, ps_cc, 1)
        for c in sends:
            c.wait_send()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    outs = (
        jax.ShapeDtypeStruct((_N * r, n), BF16),  # out
        jax.ShapeDtypeStruct((_N * r, k), E4M3),  # xg: the gathered rows
    )
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm, hbm, hbm, vmem],
            out_specs=[hbm, hbm],
            scratch_shapes=[
                pltpu.VMEM((k, n), E4M3),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((6,)), pltpu.SemaphoreType.DMA((6,)),
                pltpu.SemaphoreType.DMA((7,)), pltpu.SemaphoreType.DMA((7,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID,
                                             vmem_limit_bytes=_VMEM_LIMIT),
        name=f"ag_matmul_e4m3-r_{r}-k_{k}-n_{n}",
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
              comm: bool = True, priority: int = 0, tiles=None) -> jax.Array:
    """Fused call (TPU; ``interpret`` for CPU tests): q [R, K] e4m3 (this
    rank's rows), scale [8 R, 1] f32 (all rows, rank order), w [K, N] e4m3,
    w_scale [N] -> bf16 [8 R, N]. Call under shard_map over the 1-D mesh whose
    order ``tab`` describes."""
    r, k = q.shape
    n = w.shape[1]
    if not applies(r, k, n):
        raise ValueError(f"ag_matmul_e4m3: shard [{r}, {k}] x [{k}, {n}] not tiled")
    rank = me.reshape(1).astype(jnp.int32)
    ws = w_scale.reshape(1, n).astype(F32)
    return _fused_call(r, k, n, interpret, compute, comm, priority, tiles)(rank, jnp.asarray(tab), q, scale.astype(F32),
                                           w, ws)[0]


def ag_matmul_ref(q: jax.Array, scale: jax.Array, w: jax.Array, w_scale: jax.Array,
                  axis: str) -> jax.Array:
    """XLA reference under the same shard_map: all-gather, then the dot of
    quant._e4m3_rows_matmul."""
    qg = lax.all_gather(q, axis, tiled=True)
    acc = lax.dot(qg, w, preferred_element_type=F32)
    return (acc * scale.astype(F32) * w_scale.reshape(1, -1).astype(F32)).astype(BF16)
