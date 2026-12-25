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
"""Row-block all-to-all of e4m3 activations fused with the e4m3 x e4m3
matmul that consumes them, over the 8 TensorCores of a tpu7x 2x2x1.

Every rank holds q [8, R, K] (block d: the rows rank d owns, of this rank's K
input columns) with power-of-two row scales s [8, R / 128, 128] (lane-dense:
``s[d, c, i]`` scales row ``128 c + i`` of block d), and the weight blocks w
[8, K, N] with a per-channel scale [N]. The result is rank r's rows of
``sum_t (q_t * s_t) @ w_{block(t)} * w_scale`` as bf16 [R, N], where q_t is
the block rank t sent to r: the o_proj of a sequence-parallel step whose
attention ran head-parallel, without waiting for the whole exchange.

One Pallas call: after the entry barrier, the rank sends block d straight
into rank d's VMEM in rounds of an XOR schedule over the (x, y, core)
coordinates (round k pairs every core with the core that differs in the bits
of k, so every core sends one block and receives one per round, at most
``depth`` rounds in flight). Meanwhile it multiplies its own block, then each
source's block as it lands (per-source DMA semaphores), against that source's
K slice of the weight streamed from HBM in column tiles, scaling each partial
product by its rows' scales into an f32 accumulator; the last source's pass
writes the bf16 output.
"""

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import rows_all_to_all

BF16, F32, E4M3 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
# The same communication pattern (barrier over all 8 cores, a block to every
# peer) as the plain row all-to-all.
COLLECTIVE_ID = rows_all_to_all.COLLECTIVE_ID
_MESH = pl.DeviceIdType.MESH
_N = 8
# Of a tpu7x TensorCore's 64 MiB.
_MAX_VMEM = 60 << 20
# Rounds of the XOR schedule in send order: sibling core, the x and y
# neighbours' cores (one link each, interleaved), the diagonal chip's cores.
ROUNDS = (1, 2, 4, 3, 5, 6, 7)


def order_table(devices: Sequence, rounds: Sequence[int] = ROUNDS) -> np.ndarray:
    """int32 [8, 8] over the mesh order: row 0 is each rank itself, row k its
    partner in round ``rounds[k - 1]`` (the rank whose chip x, chip y and core
    index differ from its own in bits 1, 2 and 0 of the round). A round pairs
    ranks both ways, so row k is also whom a rank sends to at step k."""
    if len(devices) != _N:
        raise ValueError(f"a2a_matmul_e4m3 needs 8 TensorCores, got {len(devices)}")
    if sorted(rounds) != list(range(1, _N)):
        raise ValueError(f"rounds {rounds} are not a permutation of 1..7")
    chips = sorted({tuple(d.coords[:2]) for d in devices})
    if len(chips) != 4 or {d.core_on_chip for d in devices} != {0, 1}:
        raise ValueError(f"a2a_matmul_e4m3 needs 4 chips x 2 cores: {chips}")
    xs = sorted({c[0] for c in chips})
    ys = sorted({c[1] for c in chips})
    bits = {
        i: (xs.index(d.coords[0]) << 1) | (ys.index(d.coords[1]) << 2) | d.core_on_chip
        for i, d in enumerate(devices)
    }
    index = {b: i for i, b in bits.items()}
    tab = np.zeros((_N, _N), np.int32)
    for i in range(_N):
        tab[0, i] = i
        for k, rnd in enumerate(rounds, 1):
            tab[k, i] = index[bits[i] ^ rnd]
    return tab


def _vmem_bytes(
    r: int, k: int, n: int, tn: int, rc: int, nbuf: int, quant: bool = False
) -> int:
    """Received blocks and scales, the f32 accumulator, the weight tiles, the
    bf16 out tiles and one row chunk's f32 product (with ``quant``, also two
    bf16 input blocks, an e4m3 block and the scales to send), with a
    margin."""
    need = (
        _N * r * k
        + _N * r * 4
        + r * n * 4
        + nbuf * k * tn
        + 2 * r * tn * 2
        + 2 * rc * tn * 4
        + 8 * n * 4
    )
    if quant:
        need += 2 * r * k * 2 + r * k + _N * r * 4
    return -(-int(need * 1.1) // (1 << 20)) << 20


def applies(
    r: int,
    k: int,
    n: int,
    tn: int = 512,
    rc: int = 256,
    nbuf: int = 3,
    quant: bool = False,
) -> bool:
    """Whether the fused call takes blocks of ``r`` rows x ``k`` columns into
    ``n`` outputs: whole tiles, and its VMEM within _MAX_VMEM."""
    if r % 128 or r % rc or rc % 128 or k % 128 or n % tn or tn % 128:
        return False
    return _vmem_bytes(r, k, n, tn, rc, nbuf, quant) <= _MAX_VMEM


@functools.cache
def _fused_call(
    r: int,
    k: int,
    n: int,
    rotated: bool,
    interpret=None,
    compute: bool = True,  # False / comm False: benchmark removal arms only
    comm: bool = True,
    tn: int = 512,
    rc: int = 256,
    nbuf: int = 3,
    depth: int = 7,
    quant: bool = False,
):
    """(rank [1], order [8, 8], q [8, r, k] e4m3, s [8, r / 128, 128] f32,
    w [8, k, n] e4m3, w_scale [1, n] f32) -> bf16 [r, n]; with ``quant``,
    (rank, order, x [8, r, k] bf16, w, w_scale): the kernel quantizes x's
    blocks (`quantize_rows_pow2`) before it sends them.

    ``rotated``: w block j belongs to source rank (rank + j) % 8 (a replicated
    weight rotated to start at this rank's block), else to rank j."""
    if not applies(r, k, n, tn, rc, nbuf, quant):
        raise ValueError(f"a2a_matmul_e4m3: [{r}, {k}] x [{k}, {n}] not tiled")
    nt = n // tn  # weight column tiles per source
    total = _N * nt  # weight tiles over the call
    chunks = r // rc
    per = rc // 128  # scale columns per row chunk
    depth = max(1, min(depth, _N - 1))

    def kernel(rank_ref, ord_ref, *refs):
        if quant:
            x_hbm, w_hbm, ws_ref, out_hbm, xq_hbm = refs[:5]
            qbuf, ssend, xbuf, x_sem, q_sem = refs[-5:]
            scratch = refs[5:-5]
        else:
            q_hbm, s_hbm, w_hbm, ws_ref, out_hbm = refs[:5]
            scratch = refs[5:]
        (
            recv,
            srecv,
            acc,
            wbuf,
            obuf,
            q_send,
            q_recv,
            s_send,
            s_recv,
            w_sem,
            o_sem,
        ) = scratch
        me = rank_ref[0]

        def source(step):
            return ord_ref[step, me]

        def wblock(step):
            src = source(step)
            return lax.rem(src - me + _N, _N) if rotated else src

        def w_copy(g, slot):
            step, j = g // nt, lax.rem(g, nt)
            col = pl.multiple_of(j * tn, 128)
            return pltpu.make_async_copy(
                w_hbm.at[wblock(step), :, pl.ds(col, tn)], wbuf.at[slot], w_sem.at[slot]
            )

        if compute:
            for g in range(min(nbuf - 1, total)):
                w_copy(g, g).start()

        def send_copies(step):
            dst = source(step)
            qc = pltpu.make_async_remote_copy(
                (xq_hbm if quant else q_hbm).at[dst],
                recv.at[me],
                q_send.at[step],
                q_recv.at[me],
                device_id=(dst,),
                device_id_type=_MESH,
            )
            sc = pltpu.make_async_remote_copy(
                (ssend if quant else s_hbm).at[dst],
                srecv.at[me],
                s_send.at[step],
                s_recv.at[me],
                device_id=(dst,),
                device_id_type=_MESH,
            )
            return qc, sc

        def recv_copies(step):
            src = source(step)
            qc = pltpu.make_async_remote_copy(
                recv.at[src],
                recv.at[src],
                q_send.at[step],
                q_recv.at[src],
                device_id=(src,),
                device_id_type=_MESH,
            )
            sc = pltpu.make_async_remote_copy(
                srecv.at[src],
                srecv.at[src],
                s_send.at[step],
                s_recv.at[src],
                device_id=(src,),
                device_id_type=_MESH,
            )
            return qc, sc

        def local_copies(src):
            """Own block (``src`` = me), or without ``comm`` (loopback) block
            ``src`` of this rank's q standing in for what rank src sends."""
            return (
                pltpu.make_async_copy(q_hbm.at[src], recv.at[src], q_recv.at[src]),
                pltpu.make_async_copy(s_hbm.at[src], srecv.at[src], s_recv.at[src]),
            )

        def x_copy(i, blk):
            return pltpu.make_async_copy(x_hbm.at[blk], xbuf.at[i % 2], x_sem.at[i % 2])

        def quantize(i, blk, q_dst, s_dst):
            """Rows of x block ``blk`` (in xbuf slot i % 2) as e4m3 into q_dst
            [r, k] with their power-of-two scales into s_dst [r / 128, 128]:
            the bits of `quantize_rows_pow2`."""
            x_copy(i, blk).wait()

            def rows(c, carry):
                sl = pl.ds(pl.multiple_of(c * 128, 128), 128)
                x = xbuf[i % 2, sl, :].astype(F32)
                amax = jnp.max(jnp.abs(x), axis=1, keepdims=True)
                bits = lax.bitcast_convert_type(jnp.maximum(amax, 1e-30), jnp.int32)
                e = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).astype(jnp.int32)
                scale = lax.bitcast_convert_type(e << 23, F32)
                inv = lax.bitcast_convert_type((254 - e) << 23, F32)
                q_dst[sl, :] = (x * inv).astype(E4M3)
                s_dst[pl.ds(c, 1), :] = jnp.broadcast_to(scale, (128, 128)).T[:1]
                return carry

            lax.fori_loop(0, r // 128, rows, 0)

        if comm:
            barrier = pltpu.get_barrier_semaphore()
            for dv in range(_N):
                pl.semaphore_signal(barrier, 1, device_id=(dv,), device_id_type=_MESH)
            pl.semaphore_wait(barrier, _N)
        if quant:
            # Every peer's block in send order, then the own block.
            blocks = [source(step) for step in range(1, _N)] + [me]
            x_copy(0, blocks[0]).start()
            for i, blk in enumerate(blocks):
                if i + 1 < _N:
                    x_copy(i + 1, blocks[i + 1]).start()
                if i + 1 == _N or not comm:
                    quantize(i, blk, recv.at[blk], srecv.at[blk])
                else:
                    # Staged in HBM (VMEM holds the accumulator), sent from there.
                    quantize(i, blk, qbuf, ssend.at[blk])
                    stage = pltpu.make_async_copy(qbuf, xq_hbm.at[blk], q_sem.at[0])
                    stage.start()
                    stage.wait()
                    if i + 1 <= depth:
                        for c in send_copies(i + 1):
                            c.start()
        else:
            own = local_copies(me)
            for c in own:
                c.start()
            if not comm:
                for step in range(1, _N):
                    for c in local_copies(source(step)):
                        c.start()
            if comm:
                for step in range(1, depth + 1):
                    for c in send_copies(step):
                        c.start()
            for c in own:
                c.wait()

        def arrive(step):
            """Wait for the round-``step`` send to finish, start the one
            ``depth`` rounds on, then wait for step's block to land."""
            if not comm:
                if not quant:
                    for c in local_copies(source(step)):
                        c.wait()
                return
            for c in send_copies(step):
                c.wait_send()

            def start_next():
                for c in send_copies(step + depth):
                    c.start()

            if isinstance(step, int):
                if step + depth < _N:
                    start_next()
            else:
                pl.when(step + depth < _N)(start_next)

            for c in recv_copies(step):
                c.wait_recv()

        def out_copy(b, j):
            col = pl.multiple_of(j * tn, 128)
            return pltpu.make_async_copy(
                obuf.at[b], out_hbm.at[:, pl.ds(col, tn)], o_sem.at[b]
            )

        def run(step, mode):
            """Multiply step's source block into the accumulator: ``mode``
            "init" writes it, "acc" adds, "out" adds and writes the bf16
            out tiles."""
            src = source(step)
            # [128, r / 128]: column c scales rows [128 c, 128 c + 128).
            s_t = srecv[src].T

            def tile(j, carry):
                g = step * nt + j
                slot = lax.rem(g, nbuf)
                w_copy(g, slot).wait()

                @pl.when(g + nbuf - 1 < total)
                def _():
                    w_copy(g + nbuf - 1, lax.rem(g + nbuf - 1, nbuf)).start()

                col = pl.multiple_of(j * tn, 128)
                b = lax.rem(j, 2)
                if mode == "out":

                    @pl.when(j >= 2)
                    def _():
                        out_copy(b, j - 2).wait()

                for c in range(chunks):
                    p = jnp.dot(
                        recv[src, pl.ds(c * rc, rc), :],
                        wbuf[slot],
                        preferred_element_type=F32,
                    )
                    for i in range(per):
                        h = c * per + i
                        rows = pl.ds(h * 128, 128)
                        v = p[i * 128 : (i + 1) * 128] * s_t[:, h : h + 1]
                        if mode == "init":
                            acc[rows, pl.ds(col, tn)] = v
                        elif mode == "acc":
                            acc[rows, pl.ds(col, tn)] += v
                        else:
                            v = (acc[rows, pl.ds(col, tn)] + v) * ws_ref[
                                :, pl.ds(col, tn)
                            ]
                            obuf[b, rows, :] = v.astype(BF16)
                if mode == "out":
                    out_copy(b, j).start()
                return carry

            lax.fori_loop(0, nt, tile, 0)

        if compute:
            run(0, "init")

        def middle(step, carry):
            arrive(step)
            if compute:
                run(step, "acc")
            return carry

        lax.fori_loop(1, _N - 1, middle, 0)
        arrive(_N - 1)
        if compute:
            run(_N - 1, "out")
            for j in range(max(0, nt - 2), nt):
                out_copy(j % 2, j).wait()

    vmem_limit = _vmem_bytes(r, k, n, tn, rc, nbuf, quant)
    if comm:
        params = pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=vmem_limit
        )
    else:  # loopback: no barrier
        params = pltpu.CompilerParams(vmem_limit_bytes=vmem_limit)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=(
            (jax.ShapeDtypeStruct((r, n), BF16), jax.ShapeDtypeStruct((_N, r, k), E4M3))
            if quant
            else jax.ShapeDtypeStruct((r, n), BF16)
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm, hbm, vmem] if quant else [hbm, hbm, hbm, vmem],
            out_specs=(hbm, hbm) if quant else hbm,
            scratch_shapes=[
                pltpu.VMEM((_N, r, k), E4M3),
                pltpu.VMEM((_N, r // 128, 128), F32),
                pltpu.VMEM((r, n), F32),
                pltpu.VMEM((nbuf, k, tn), E4M3),
                pltpu.VMEM((2, r, tn), BF16),
                pltpu.SemaphoreType.DMA((_N,)),
                pltpu.SemaphoreType.DMA((_N,)),
                pltpu.SemaphoreType.DMA((_N,)),
                pltpu.SemaphoreType.DMA((_N,)),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.SemaphoreType.DMA((2,)),
            ]
            + (
                [
                    pltpu.VMEM((r, k), E4M3),
                    pltpu.VMEM((_N, r // 128, 128), F32),
                    pltpu.VMEM((2, r, k), BF16),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((1,)),
                ]
                if quant
                else []
            ),
        ),
        compiler_params=params,
        name=f"a2a_matmul_e4m3-r_{r}-k_{k}-n_{n}",
        **kw,
    )


def a2a_matmul(
    q: jax.Array,
    s: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    me: jax.Array,
    order: np.ndarray,
    rotated: bool = False,
    interpret=None,
    compute: bool = True,
    comm: bool = True,
    **tuning,
) -> jax.Array:
    """Fused call (TPU; ``interpret`` for CPU tests): q [8, R, K] e4m3 (block
    d bound for mesh rank d), s [8, R / 128, 128] f32 (its row scales), w
    [8, K, N] e4m3, w_scale [N] -> bf16 [R, N]. Call under shard_map over the
    1-D mesh whose order ``order`` (`order_table`) describes. ``compute``
    False drops the products; ``comm`` False replaces the transfers by local
    copies of this rank's own blocks (block t as if rank t sent it; runs on
    one device): removal arms for benchmarks, not for serving."""
    _, r, k = q.shape
    n = w.shape[-1]
    if q.shape[0] != _N or w.shape != (_N, k, n) or s.shape != (_N, r // 128, 128):
        raise ValueError(
            f"a2a_matmul_e4m3: q {q.shape}, s {s.shape}, w {w.shape} do not match"
        )
    rank = me.reshape(1).astype(jnp.int32)
    ws = w_scale.reshape(1, n).astype(F32)
    call = _fused_call(r, k, n, rotated, interpret, compute, comm, **tuning)
    return call(rank, jnp.asarray(order), q, s.astype(F32), w, ws)


def a2a_quant_matmul(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    me: jax.Array,
    order: np.ndarray,
    rotated: bool = False,
    interpret=None,
    compute: bool = True,
    comm: bool = True,
    **tuning,
) -> jax.Array:
    """`a2a_matmul` of x [8, R, K] bf16 quantized in the kernel, block by
    block in send order, to e4m3 rows with power-of-two scales (the bits of
    `quantize_rows_pow2`), so the first sends start after one block's
    quantization instead of all of x's."""
    _, r, k = x.shape
    n = w.shape[-1]
    if x.shape[0] != _N or w.shape != (_N, k, n) or x.dtype != BF16:
        raise ValueError(f"a2a_matmul_e4m3: x {x.shape} {x.dtype}, w {w.shape}")
    rank = me.reshape(1).astype(jnp.int32)
    ws = w_scale.reshape(1, n).astype(F32)
    call = _fused_call(r, k, n, rotated, interpret, compute, comm, quant=True, **tuning)
    return call(rank, jnp.asarray(order), x, w, ws)[0]


def quantize_rows_pow2(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """e4m3 rows of bf16 ``x`` and their f32 scales, each the least power of
    two >= amax / 448, from amax's f32 bits: the kernel's quantization."""
    amax = jnp.max(jnp.abs(x.astype(F32)), axis=-1, keepdims=True)
    bits = lax.bitcast_convert_type(jnp.maximum(amax, 1e-30), jnp.uint32)
    # 448 = 1.75 * 2**8: amax's exponent less 8, plus one above a 1.75 mantissa.
    e = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000)
    scale = lax.bitcast_convert_type(e << 23, F32)
    inv = lax.bitcast_convert_type((254 - e) << 23, F32)
    return (x.astype(F32) * inv).astype(E4M3), scale


def a2a_matmul_ref(
    q: jax.Array,
    s: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    axis: str,
    me: jax.Array,
    rotated: bool = False,
) -> jax.Array:
    """XLA reference under the same shard_map: the all-to-all, then one f32
    product per source block, scaled by its rows' scales, summed in f32 and
    scaled per channel."""
    qr = lax.all_to_all(q, axis, 0, 0, tiled=True)  # block t: from rank t
    sr = lax.all_to_all(s, axis, 0, 0, tiled=True).reshape(_N, -1, 1)
    if rotated:
        idx = (jnp.arange(_N) - me.reshape(())) % _N
        w = jnp.take(w, idx, axis=0)  # block t: source rank t's
    acc = jnp.einsum("tri,tin->trn", qr, w, preferred_element_type=F32) * sr
    out = acc.sum(0) * w_scale.reshape(1, -1).astype(F32)
    return out.astype(BF16)
