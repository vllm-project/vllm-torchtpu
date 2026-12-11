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
"""TP all-reduce, residual add and RMSNorm, then an FP8 weight-streaming
matmul or gated MLP, in one Pallas call.

At decode a dense layer's row-parallel output is all-reduced, added to the
residual and RMS-normalized before the next linear reads it. Run as separate
ops, the all-reduce (small_all_reduce: ~14 us at 16 rows over 8 tpu7x ranks,
bound on cross-chip DMA latency) moves almost no HBM bytes, and the linear
after it then streams its whole weight from HBM. Here the weight tiles the
linear reads first are copied into VMEM from kernel entry, under the
all-reduce, and the rest stream through a 4-deep ring as in `fp8_stream`:

  entry     the first `prefix` weight tiles, the residual, the norm weight
            and the weight scales start copying into VMEM;
  reduce    small_all_reduce's two rounds, gathering the sum into VMEM;
  norm      residual += sum (rounded to bf16, written back as the new
            residual), then RMSNorm in f32 with the weight multiply in f32
            (ir_ops.fused_add_rms_norm), then per-row FP8 quantization;
  stream    the weight tiles in order, `fp8_stream._NBUF` copies in flight
            past the prefix; a gated MLP applies SiluAndMul to the gate|up
            product, quantizes it and streams the down weight next.

The all-reduce's arithmetic is small_all_reduce's (an f32 sum in rank order
rounded to bf16 once), so the residual matches the unfused ops bit for bit;
the linear's matches `fp8_stream`.

Given a front weight, the call also runs the row-parallel FP8 linear whose
output is all-reduced (an attention block's o_proj): its weight streams in
rank-sized column chunks, the chunk owned by the next rank first and this
rank's own last, and each finished chunk goes straight to its owner's
receive slot. The all-reduce's first round so runs under the front weight's
stream, and the prefix copies start once that stream has landed. Each chunk
is `fp8_stream_matmul`'s arithmetic for its columns (the same K tiles, in
the same order), so the sum is the unfused ops' bit for bit.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import small_all_reduce as sar
from vllm_torchtpu.kernels.megablox.gmm_v2 import silu_and_mul_bf16
from vllm_torchtpu.kernels.quantized_matmul import fp8_stream

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, fp8_stream.FP8
_NBUF = fp8_stream._NBUF
# Row pieces each rank-sized column chunk of a front linear's weight streams in.
_FRONT_PIECES = 2
# A weight tile multiplied from VMEM takes about half its HBM copy's time
# (an MXU weight push vs the HBM stream), so the ring advances one copy per
# two tiles read from VMEM.
_FREE_READS_PER_COPY = 2
_MESH = pl.DeviceIdType.MESH
# VMEM one call may plan: the weight prefix is sized to fill it.
_MAX_VMEM_BYTES = 48 * 1024 * 1024


def _vmem_headroom(m: int, h: int) -> int:
    """VMEM left beside the scratch for Mosaic's own values: the f32 RMSNorm
    rows and 1 MiB (at h 12288, 16 and 32 rows compile with up to 2 more
    weight tiles than planned)."""
    return m * h * 4 + (1 << 20)


def _part_rows(k: int, w: int, rows: int) -> int:
    """Rows of one copy of a rank column chunk [k, w] of a weight: the most
    whole K tiles of `rows` rows dividing k that fit fp8_stream._TILE_BYTES."""
    piece = max(rows, fp8_stream._TILE_BYTES // w // rows * rows)
    while k % piece:
        piece -= rows
    return piece


def _scratch(n, m, h, n1, n2, kx, slots1, norm_dtype, out_parts=False) -> list:
    """The call's scratch, in the order `_kernel` takes it, with `slots1`
    slots for the first weight's prefix and ring."""
    w = h // n
    nout = w if out_parts else n1 if n2 is None else n2
    rows1 = fp8_stream._tile_rows(h, n1)
    scratch = [
        *sar.scratch_shapes(n, m, w),
        pltpu.VMEM((m, h), BF16),  # all-reduced sum
        pltpu.VMEM((m, h), BF16),  # residual
        pltpu.VMEM((h,), norm_dtype),  # norm weight
        pltpu.VMEM((n1,), F32),  # first weight's scale
        pltpu.VMEM((m, nout), BF16),  # out
        pltpu.SemaphoreType.DMA((6,)),
        pltpu.VMEM((m, h), FP8),  # quantized normed rows
        pltpu.VMEM((m, 1), F32),
        pltpu.VMEM((slots1, rows1, n1), FP8),  # first weight's prefix + ring
        pltpu.SemaphoreType.DMA((slots1,)),
        pltpu.VMEM((m, n1), F32),
    ]
    if n2 is not None and out_parts:
        inter = n1 // 2
        piece = _part_rows(inter, w, fp8_stream._tile_rows(inter, n2))
        scratch += [
            pltpu.VMEM((n, w), F32),  # down scale, one chunk per owner
            pltpu.VMEM((m, inter), FP8),  # quantized activation
            pltpu.VMEM((m, 1), F32),
            pltpu.VMEM((_NBUF, piece, w), FP8),  # down ring of column pieces
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.VMEM((m, w), F32),  # chunk accumulator
            pltpu.VMEM((n - 1, m, w), BF16),  # chunks in flight to their owners
            pltpu.SemaphoreType.DMA((n - 1,)),  # sends
            pltpu.SemaphoreType.DMA((n,)),  # receives, by sender
            pltpu.SemaphoreType.DMA((n,)),  # down scale chunks
        ]
    elif n2 is not None:
        inter = n1 // 2
        scratch += [
            pltpu.VMEM((n2,), F32),  # down scale
            pltpu.VMEM((m, inter), FP8),  # quantized activation
            pltpu.VMEM((m, 1), F32),
            pltpu.VMEM((_NBUF, fp8_stream._tile_rows(inter, n2), n2), FP8),  # down ring
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.VMEM((m, n2), F32),
        ]
    if kx is not None:
        scratch += [
            pltpu.VMEM((m, kx), BF16),  # front input rows
            pltpu.VMEM((m, kx), FP8),
            pltpu.VMEM((m, 1), F32),
            pltpu.VMEM((n, w), F32),  # front scale, one chunk per step
            pltpu.VMEM((_NBUF, kx // _FRONT_PIECES, w), FP8),  # front weight ring
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.VMEM((m, w), F32),  # chunk accumulator
            pltpu.VMEM((n - 1, m, w), BF16),  # chunks in flight to their owners
            pltpu.SemaphoreType.DMA((n + 1,)),
        ]
    return scratch


def _vmem_bytes(scratch) -> int:
    """VMEM of the scratch's buffers, each padded to whole (sublane, lane)
    tiles of its dtype; a 1-D buffer counts as one row of tiles, which
    overstates it by up to the tile's sublanes."""
    total = 0
    for ref in scratch:
        if ref.memory_space != pltpu.MemorySpace.VMEM:
            continue
        size = jnp.dtype(ref.dtype).itemsize
        sublanes = 32 // size
        *lead, cols = ref.shape
        rows = lead.pop() if lead else 1
        tiles = -(-rows // sublanes) * -(-cols // fp8_stream._LANES)
        for d in lead:
            tiles *= d
        total += tiles * sublanes * fp8_stream._LANES * size
    return total


def _plan(
    m: int,
    h: int,
    n1: int,
    n2: int | None,
    max_prefix: int | None = None,
    kx: int | None = None,
    n: int = 8,
    out_parts: bool = False,
):
    """(rows1, tiles1, rows2, tiles2, prefix, vmem_bytes) of one call; with
    out_parts, tiles2 counts the down weight's column-chunk copies.

    A plain matmul (n2 None) holds its whole weight; a gated MLP holds as
    many gate|up tiles as fit `_MAX_VMEM_BYTES` beside the rest of its
    scratch and `_vmem_headroom`, and leaves `_NBUF` gate|up tiles to
    stream after the prefix.
    """
    rows1 = fp8_stream._tile_rows(h, n1)
    tiles1 = h // rows1
    tile1 = _vmem_bytes([pltpu.VMEM((1, rows1, n1), FP8)])
    # The norm weight's dtype is the caller's: count it as F32.
    scratch = _scratch(n, m, h, n1, n2, kx, 0, F32, out_parts)
    fixed = _vmem_bytes(scratch) + _vmem_headroom(m, h)
    if n2 is None:
        return rows1, tiles1, 0, 0, tiles1, fixed + tiles1 * tile1
    inter = n1 // 2
    rows2 = fp8_stream._tile_rows(inter, n2)
    prefix = min((_MAX_VMEM_BYTES - fixed) // tile1, tiles1 - _NBUF)
    if max_prefix is not None:
        prefix = min(prefix, max_prefix)
    prefix = max(prefix, 0)
    slots = max(prefix, _NBUF)
    tiles2 = inter // rows2
    if out_parts:
        tiles2 = n * (inter // _part_rows(inter, h // n, rows2))
    return rows1, tiles1, rows2, tiles2, prefix, fixed + slots * tile1


def _front_supported(n: int, h: int, kx: int) -> bool:
    """A front linear [kx, h] whose rank-sized column chunks split into
    `_FRONT_PIECES` row pieces of whole `fp8_stream` K tiles."""
    piece = kx // _FRONT_PIECES
    return (
        kx % _FRONT_PIECES == 0
        and piece % fp8_stream._tile_rows(kx, h) == 0
        and (h // n) % fp8_stream._LANES == 0
    )


def supports(
    n: int,
    m: int,
    h: int,
    n1: int,
    n2: int | None = None,
    kx: int | None = None,
    out_parts: bool = False,
) -> bool:
    """Whether one call takes m rows of hidden size h over n ranks, into an
    FP8 [h, n1] matmul or, given n2, a gated MLP with a [h, n1] gate|up and a
    [n1 / 2, n2] down weight (given out_parts, n2 = h), after (given kx) a
    front [kx, h] FP8 linear: the all-reduce's geometry at m padded to whole
    bf16 row tiles, at most fp8_stream.MAX_ROWS rows, lane-aligned weights
    and a VMEM plan under _MAX_VMEM_BYTES."""
    mp = -(-m // sar.tile_rows()) * sar.tile_rows()
    lanes = fp8_stream._LANES
    if not (
        1 <= m <= fp8_stream.MAX_ROWS
        and sar.supported(n, mp, h, BF16)
        and h % lanes == 0
        and n1 % lanes == 0
    ):
        return False
    if n2 is not None and ((n1 // 2) % lanes or n2 % lanes):
        return False
    if out_parts and n2 != h:
        return False
    if kx is not None and not (kx % lanes == 0 and _front_supported(n, h, kx)):
        return False
    plan = _plan(mp, h, n1, n2, kx=kx, n=n, out_parts=out_parts)
    return plan[-1] <= _MAX_VMEM_BYTES


def _operands_supported(n, x, norm_w, w1, s1, w2, s2, wx, sx, out_parts) -> bool:
    m = x.shape[0]
    h = norm_w.shape[0]
    n1 = w1.shape[1]
    n2 = None if w2 is None else w2.shape[1]
    weights = [(h, w1, s1)] + ([] if w2 is None else [(n1 // 2, w2, s2)])
    kx = None
    if wx is not None:
        kx = x.shape[1]
        weights.append((kx, wx, sx))
    return (
        x.dtype == BF16
        and norm_w.shape == (h,)
        and (wx is None or wx.shape[1] == h)
        and (wx is not None or x.shape[1] == h)
        and all(fp8_stream._weight_supported(k, w, s) for k, w, s in weights)
        and supports(n, m, h, n1, n2, kx, out_parts)
    )


def _row(ref):
    """A 1-D VMEM ref's value as one row."""
    return ref[...].reshape(1, ref.shape[0])


class _Local:
    """The own chunk of a front linear, stored straight into its receive slot."""

    def wait(self):
        pass


def _front(me, refs, recv, ar, *, n, w, kx, rows_x, drain):
    """The all-reduce's first round for a row-parallel front linear: every
    column chunk of x @ wx is computed in the order its owner rank comes
    after this one (the own chunk last) and sent to the owner as soon as it
    is done, while the next chunks' weight streams. The copies in `drain`
    take the ring's free places once the front's own copies have all
    started, so HBM keeps streaming through the front's last pieces.
    Returns what `sar.finish` takes."""
    x_hbm, sx_hbm, wx_hbm, x_v, xq_v, xs_v, sx_v, xbuf, xsem, acc_x, send_v, fsem = refs
    _, _, rs_send, rs_recv, _, _, _ = ar
    piece = kx // _FRONT_PIECES
    owners = [lax.rem(me + 1 + i, n) for i in range(n)]  # the own chunk last

    def chunk_cols(i):
        return pl.ds(pl.multiple_of(owners[i] * w, w), w)

    def weight_copy(q):
        i, p = divmod(q, _FRONT_PIECES)
        return pltpu.make_async_copy(
            wx_hbm.at[pl.ds(p * piece, piece), chunk_cols(i)],
            xbuf.at[q % _NBUF],
            xsem.at[q % _NBUF],
        )

    pieces = n * _FRONT_PIECES
    small = [pltpu.make_async_copy(x_hbm, x_v, fsem.at[0])] + [
        pltpu.make_async_copy(sx_hbm.at[chunk_cols(i)], sx_v.at[i], fsem.at[1 + i])
        for i in range(n)
    ]
    for c in small:
        c.start()
    for q in range(min(_NBUF, pieces)):
        weight_copy(q).start()
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    small[0].wait()
    xq_v[...], xs_v[...] = fp8_stream._quantize_rows(x_v[...])

    scatter = []
    for i in range(n):
        for p in range(_FRONT_PIECES):
            q = i * _FRONT_PIECES + p
            weight_copy(q).wait()
            for j in range(piece // rows_x):
                k = p * piece + j * rows_x
                y = jax.lax.dot_general(
                    xq_v[:, pl.ds(k, rows_x)],
                    xbuf[q % _NBUF, pl.ds(j * rows_x, rows_x), :],
                    fp8_stream._NN,
                    preferred_element_type=F32,
                )
                if k == 0:
                    acc_x[...] = y
                else:
                    acc_x[...] += y
            if q + _NBUF < pieces:
                weight_copy(q + _NBUF).start()
            elif q + _NBUF - pieces < len(drain):
                drain[q + _NBUF - pieces].start()
        small[1 + i].wait()
        part = (acc_x[...] * xs_v[...] * sx_v[pl.ds(i, 1), :]).astype(BF16)
        if i == n - 1:
            recv[me] = part
            continue
        send_v[i] = part
        if i == 0:
            pl.semaphore_wait(barrier, n)
        copy = pltpu.make_async_remote_copy(
            send_v.at[i],
            recv.at[me],
            rs_send.at[i + 1],
            rs_recv.at[me],
            device_id=(owners[i],),
            device_id_type=_MESH,
        )
        copy.start()
        scatter.append(copy)
    return _Local(), scatter


def _cols(ref, t, w):
    """Column chunk t of width w (rank t's chunk) of a 2-D ref."""
    return ref.at[:, pl.ds(pl.multiple_of(t * w, w), w)]


def _start_from_parts(me, x_ref, ar, then, *, n, w):
    """What `sar.start` returns when x_ref already holds, in column chunk s,
    the partial rank s sent this rank (an `out_parts` call's output): each
    chunk is copied into its receive slot, and the barrier is waited, since
    `sar.finish` writes to every rank. `then()` starts the call's other
    copies once these are queued: queued after a weight's copies from HBM,
    the partials' copies wait for them (+6 us per call at 16 rows)."""
    recv, _, _, rs_recv, _, _, loc = ar
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    own = pltpu.make_async_copy(_cols(x_ref, me, w), recv.at[me], loc.at[0])
    own.start()
    for s in range(n):

        @pl.when(s != me)
        def _peer():
            # Waited in sar.finish by the receive descriptor of the slot.
            pltpu.make_async_copy(_cols(x_ref, s, w), recv.at[s], rs_recv.at[s]).start()

    then()
    pl.semaphore_wait(barrier, n)
    return own, []


def _kernel(
    rank_ref,
    *refs,
    n,
    w,
    eps,
    rows1,
    tiles1,
    rows2,
    tiles2,
    prefix,
    kx,
    rows_x,
    out_parts,
    x_parts,
):
    gated = tiles2 > 0
    n_in = (7 if gated else 5) + (2 if kx else 0)
    x_hbm, res_hbm, nw_hbm, s1_hbm, w1_hbm = refs[:5]
    s2_hbm, w2_hbm = refs[5:7] if gated else (None, None)
    out_hbm, res_out_hbm = refs[n_in : n_in + 2]
    scratch = refs[n_in + 2 :]
    ar, scratch = scratch[:7], scratch[7:]
    total_v, res_v, nw_v, s1_v, o_v, io_sem, xq_v, xs_v, w1buf, sem1, acc1 = scratch[
        :11
    ]
    scratch = scratch[11:]
    if gated:
        (s2_v, hq_v, hs_v, w2buf, sem2, acc2), scratch = scratch[:6], scratch[6:]
    if out_parts:
        (send2, send2_sem, recv2_sem, s2_sem), scratch = scratch[:4], scratch[4:]
    me = rank_ref[0]
    slots1 = w1buf.shape[0]
    tiles = tiles1 + tiles2
    # The down weight's rank column chunks, the next rank's first, the own last.
    owners = [lax.rem(me + 1 + i, n) for i in range(n)]
    piece2 = w2buf.shape[1] if out_parts else rows2
    pieces2 = tiles2 // n

    def weight_copy(g):
        if g < tiles1:
            src, buf, sem, slot = (
                w1_hbm.at[pl.ds(g * rows1, rows1), :],
                w1buf,
                sem1,
                g % slots1,
            )
        else:
            j = g - tiles1
            if out_parts:
                i, p = divmod(j, pieces2)
                cols = pl.ds(pl.multiple_of(owners[i] * w, w), w)
                src = w2_hbm.at[pl.ds(p * piece2, piece2), cols]
            else:
                src = w2_hbm.at[pl.ds(j * rows2, rows2), :]
            buf, sem, slot = w2buf, sem2, j % _NBUF
        return pltpu.make_async_copy(src, buf.at[slot], sem.at[slot])

    small = [(res_hbm, res_v), (nw_hbm, nw_v), (s1_hbm, s1_v)]
    if gated and not out_parts:
        small.append((s2_hbm, s2_v))
    small = [
        pltpu.make_async_copy(s, d, io_sem.at[i]) for i, (s, d) in enumerate(small)
    ]
    if out_parts:
        s2_chunks = [
            pltpu.make_async_copy(
                s2_hbm.at[pl.ds(pl.multiple_of(owners[i] * w, w), w)],
                s2_v.at[i],
                s2_sem.at[i],
            )
            for i in range(n)
        ]
        small += s2_chunks
    for c in small:
        c.start()
    started = prefix
    if kx:
        # The front weight streams first; the prefix copies start as its ring
        # drains, the rest once it has landed, under the all-reduce's second
        # round.
        sx_hbm, wx_hbm = refs[n_in - 2 : n_in]
        drained = min(_NBUF, started)
        started_ar = _front(
            me,
            (x_hbm, sx_hbm, wx_hbm, *scratch),
            ar[0],
            ar,
            n=n,
            w=w,
            kx=kx,
            rows_x=rows_x,
            drain=[weight_copy(g) for g in range(drained)],
        )
        for g in range(drained, started):
            weight_copy(g).start()
    else:

        def start_prefix():
            for g in range(started):
                weight_copy(g).start()

        if x_parts:
            started_ar = _start_from_parts(me, x_hbm, ar, start_prefix, n=n, w=w)
        else:
            start_prefix()
            started_ar = sar.start(me, x_hbm, ar, n=n, w=w)
    sends = list(sar.finish(me, total_v, ar, started_ar, n=n, w=w))
    small[0].wait()
    small[1].wait()
    r = (total_v[...].astype(F32) + res_v[...].astype(F32)).astype(BF16)
    res_v[...] = r
    res_copy = pltpu.make_async_copy(res_v, res_out_hbm, io_sem.at[4])
    res_copy.start()
    y = r.astype(F32)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=1, keepdims=True) + eps)
    y = (y * _row(nw_v).astype(F32)).astype(BF16)
    xq_v[...], xs_v[...] = fp8_stream._quantize_rows(y)

    for g in range(started, min(_NBUF, tiles)):
        weight_copy(g).start()
    started = max(started, min(_NBUF, tiles))

    waited = set()
    free_reads = 0

    def wait(g):
        if g not in waited:
            weight_copy(g).wait()
            waited.add(g)

    def startable(t, g):
        """Whether tile t's slot is free once tile g is read."""
        if t < tiles1:
            return t < slots1 or t - slots1 <= g
        return t - tiles1 < _NBUF or t - _NBUF <= g

    def refill(g):
        """Start the copies due once tile g is read: past the prefix and past
        the copies already waited, keep _NBUF in flight."""
        nonlocal started
        landed = max(waited, default=g)
        target = max(g + _NBUF, min(g + slots1, slots1 + _NBUF - 1), landed + _NBUF)
        while started <= min(target, tiles - 1) and startable(started, g):
            weight_copy(started).start()
            started += 1

    def read_ahead(g):
        """After tile g was read without waiting on HBM (a prefix tile, or one
        waited ahead), wait the oldest copy in flight on every
        _FREE_READS_PER_COPY-th such read and start the next one: the ring
        keeps streaming while the tiles already in VMEM are multiplied."""
        nonlocal free_reads
        free_reads += 1
        if free_reads % _FREE_READS_PER_COPY:
            return
        ring = range(max(g + 1, prefix), started)
        pending = [t for t in ring if t not in waited]
        if pending:
            wait(pending[0])
            refill(g)

    def stream(first, count, rows, lhs, buf, acc):
        for j in range(count):
            g = first + j
            free = g < prefix or g in waited
            wait(g)
            slot = j % (slots1 if g < tiles1 else _NBUF)
            y = jax.lax.dot_general(
                lhs[:, pl.ds(j * rows, rows)],
                buf[slot],
                fp8_stream._NN,
                preferred_element_type=F32,
            )
            if j == 0:
                acc[...] = y
            else:
                acc[...] += y
            refill(g)
            if free:
                read_ahead(g)

    stream(0, tiles1, rows1, xq_v, w1buf, acc1)
    small[2].wait()
    h = (acc1[...] * xs_v[...] * _row(s1_v)).astype(BF16)
    if gated:
        inter = h.shape[1] // 2
        hq_v[...], hs_v[...] = fp8_stream._quantize_rows(
            silu_and_mul_bf16(h[:, :inter], h[:, inter:])
        )
    if out_parts:
        # Each rank column chunk of the down projection goes to its owner as
        # soon as it is done, into column chunk `me` of the owner's output:
        # the next call's all-reduce starts from those (`x_parts`). Each
        # chunk accumulates the K tiles of the whole-width stream in order.
        for i in range(n):
            for p in range(pieces2):
                q = i * pieces2 + p
                wait(tiles1 + q)
                for j in range(piece2 // rows2):
                    k = p * piece2 + j * rows2
                    y = jax.lax.dot_general(
                        hq_v[:, pl.ds(k, rows2)],
                        w2buf[q % _NBUF, pl.ds(j * rows2, rows2), :],
                        fp8_stream._NN,
                        preferred_element_type=F32,
                    )
                    if k == 0:
                        acc2[...] = y
                    else:
                        acc2[...] += y
                refill(tiles1 + q)
            s2_chunks[i].wait()
            part = (acc2[...] * hs_v[...] * s2_v[pl.ds(i, 1), :]).astype(BF16)
            if i == n - 1:
                o_v[...] = part
                out_copy = pltpu.make_async_copy(
                    o_v, _cols(out_hbm, me, w), io_sem.at[5]
                )
                out_copy.start()
                continue
            send2[i] = part
            copy = pltpu.make_async_remote_copy(
                send2.at[i],
                _cols(out_hbm, me, w),
                send2_sem.at[i],
                recv2_sem.at[me],
                device_id=(owners[i],),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        for s in range(n):

            @pl.when(s != me)
            def _received():
                dst = _cols(out_hbm, s, w)
                pltpu.make_async_copy(dst, dst, recv2_sem.at[s]).wait_recv()

    else:
        if gated:
            stream(tiles1, tiles2, rows2, hq_v, w2buf, acc2)
            small[3].wait()
            h = (acc2[...] * hs_v[...] * _row(s2_v)).astype(BF16)
        o_v[...] = h
        out_copy = pltpu.make_async_copy(o_v, out_hbm, io_sem.at[5])
        out_copy.start()
    for c in sends:
        c.wait_send()
    res_copy.wait()
    out_copy.wait()


@functools.cache
def _build(
    n,
    m,
    h,
    n1,
    n2,
    eps,
    norm_dtype,
    kx=None,
    max_prefix=None,
    out_parts=False,
    x_parts=False,
):
    rows1, tiles1, rows2, tiles2, prefix, vmem = _plan(
        m, h, n1, n2, max_prefix, kx, n, out_parts
    )
    w = h // n
    gated = n2 is not None
    nout = n2 if gated else n1
    slots1 = tiles1 if not gated else max(prefix, _NBUF)
    scratch = _scratch(n, m, h, n1, n2, kx, slots1, norm_dtype, out_parts)
    rows_x = None if kx is None else fp8_stream._tile_rows(kx, h)
    any_space = pl.BlockSpec(memory_space=pl.ANY)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    # The residual crosses attention: kept in HBM, XLA adds no copy around it.
    # So are x_parts' partials, written to HBM by the previous call's peers.
    in_specs = [hbm if x_parts else any_space, hbm, hbm, hbm, hbm]
    in_specs += [hbm, hbm] if gated else []
    in_specs += [hbm, hbm] if kx is not None else []
    kind = f"gated_mlp_i{n1 // 2}_n{n2}_p{prefix}" if gated else f"matmul_n{n1}"
    kind += "_scatter" if out_parts else ""
    front = "" if kx is None else f"matmul_k{kx}_"
    front += "parts_" if x_parts else ""
    return pl.pallas_call(
        functools.partial(
            _kernel,
            n=n,
            w=w,
            eps=eps,
            rows1=rows1,
            tiles1=tiles1,
            rows2=rows2,
            tiles2=tiles2,
            prefix=prefix,
            kx=kx,
            rows_x=rows_x,
            out_parts=out_parts,
            x_parts=x_parts,
        ),
        out_shape=(
            # Peers write their chunks of out_parts' output: kept in HBM.
            pltpu.MemorySpace.HBM((m, nout), BF16)
            if out_parts
            else jax.ShapeDtypeStruct((m, nout), BF16),
            pltpu.MemorySpace.HBM((m, h), BF16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=(hbm if out_parts else any_space, hbm),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem, collective_id=sar.COLLECTIVE_ID
        ),
        name=f"{front}all_reduce_fp8_stream_{kind}-m_{m}-h_{h}-n_{n}",
    )


def all_reduce_norm_linear(
    x,
    residual,
    norm_w,
    rank,
    w1,
    s1,
    w2=None,
    s2=None,
    wx=None,
    sx=None,
    *,
    n,
    eps,
    max_prefix=None,
    out_parts=False,
    x_parts=False,
):
    """Per-rank body (inside shard_map over the n ranks of the all-reduce):
    with t the sum over the ranks of x or, given the front weight wx [kx, h],
    of the per-channel FP8 matmul x @ wx (x [m, kx], scale sx), returns
    (linear(rms_norm(residual + t)), residual + t), with the RMSNorm weight
    norm_w [h] and linear the per-channel FP8 matmul by w1 [h, n1] or, given
    w2, down(SiluAndMul(gate_up)) with w1 the merged gate|up weight and w2
    [n1 / 2, n2] the down weight. Operands must pass `supports`.

    The gated MLP's output (n2 = h) is all-reduced by the next call. With
    out_parts it is returned as the all-reduce's first round: column chunk s
    holds rank s's partial of this rank's columns, sent while the rest of the
    down weight streams. The call taking it passes x_parts (x [m, h]); every
    rank's calls must agree."""
    if x_parts and wx is not None:
        raise ValueError("x_parts takes no front weight")
    if not _operands_supported(n, x, norm_w, w1, s1, w2, s2, wx, sx, out_parts):
        raise ValueError(
            f"all_reduce_fp8_stream does not take x {x.shape} {x.dtype}, "
            f"norm_w {norm_w.shape}, w1 {w1.shape} {w1.dtype}, "
            f"w2 {None if w2 is None else w2.shape}, "
            f"wx {None if wx is None else wx.shape}"
        )
    m = x.shape[0]
    h = norm_w.shape[0]
    tr = sar.tile_rows()
    mp = -(-m // tr) * tr
    if mp != m:
        pad = ((0, mp - m), (0, 0))
        x, residual = jnp.pad(x, pad), jnp.pad(residual, pad)
    # Every weight and parameter stays in HBM in its stored shape, where the
    # kernel copies it from: XLA would otherwise stage or relayout it with
    # ops around the call.
    pin = functools.partial(
        pltpu.with_memory_space_constraint, memory_space=pltpu.MemorySpace.HBM
    )
    weights = [pin(s1.astype(F32)), pin(w1)]
    n2 = None
    if w2 is not None:
        n2 = w2.shape[1]
        weights += [pin(s2.astype(F32)), pin(w2)]
    kx = None
    if wx is not None:
        kx = x.shape[1]
        weights += [pin(sx.astype(F32)), pin(wx)]
    call = _build(
        n,
        mp,
        h,
        w1.shape[1],
        n2,
        float(eps),
        norm_w.dtype,
        kx,
        max_prefix,
        out_parts,
        x_parts,
    )
    out, res = call(
        rank.reshape((1,)).astype(jnp.int32),
        pin(x) if x_parts else x,
        pin(residual),
        pin(norm_w),
        *weights,
    )
    return (out, res) if mp == m else (out[:m], res[:m])
