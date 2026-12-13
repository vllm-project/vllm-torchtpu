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

Given the `[cos | sin]` rows of its tokens, a tail linear that is a qkv
projection (q heads, one k head, one v head of 128) rotates q and k as
`rope_inputs.rope_qkv_rows` does and returns them, with v, in RPA v3's packed
inputs: the next attention then takes them with no XLA op in between.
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
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import rope_inputs

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, fp8_stream.FP8
_NBUF = fp8_stream._NBUF
# Row pieces each rank-sized column chunk of a front linear's weight streams in.
_FRONT_PIECES = 2
# A weight tile multiplied from VMEM takes about half its HBM copy's time
# (an MXU weight push vs the HBM stream), so the ring advances one copy per
# two tiles read from VMEM.
_FREE_READS_PER_COPY = 2
_MESH = pl.DeviceIdType.MESH
# VMEM a call must fit to be taken (`supports`); the weight prefix is sized
# to fill it. Above 16 rows the first all-reduce outlasts the copies of that
# prefix, so a wider call sizes its prefix to `_MAX_VMEM_BYTES_WIDE`; at 16
# rows a bigger prefix measured slower.
_MAX_VMEM_BYTES = 48 * 1024 * 1024
_MAX_VMEM_BYTES_WIDE = 60 * 1024 * 1024
# Mosaic's runtime semaphore and bounds checks; tests turn them on.
_CHECKS = False
# Rows a rotating tail rotates at a time (`rope_inputs.store_rotated_rows`).
_ROPE_ROWS = 16


def _max_vmem_bytes(m: int) -> int:
    """VMEM a call of m (padded) rows plans."""
    return _MAX_VMEM_BYTES if m <= 16 else _MAX_VMEM_BYTES_WIDE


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


def _rope_heads(n3: int) -> int:
    """q heads of a qkv tail linear of n3 columns (one k and one v head)."""
    return n3 // rope_inputs.HEAD_DIM - 2


def _scratch(
    n, m, h, n1, n2, kx, slots1, norm_dtype, out_parts=False, n3=None, rope=False
) -> list:
    """The call's scratch, in the order `_kernel` takes it, with `slots1`
    slots for the first weight's prefix and ring; given n3 (a tail linear),
    without them: `_scoped` holds them."""
    w = h // n
    nout = n3 if n3 is not None else w if out_parts else n1 if n2 is None else n2
    rows1 = fp8_stream._tile_rows(h, n1)
    w1buf = [] if n3 is not None else [pltpu.VMEM((slots1, rows1, n1), FP8)]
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
        *w1buf,  # first weight's prefix + ring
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
    if n3 is not None:
        scratch += [
            pltpu.VMEM((h,), norm_dtype),  # tail norm weight
            pltpu.VMEM((n3,), F32),  # tail weight's scale
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((h // fp8_stream._tile_rows(h, n3),)),
        ]
    if rope:
        assert n3 is not None, "only a tail linear's output is rotated"
        d = rope_inputs.HEAD_DIM
        scratch += [
            pltpu.VMEM((m, d), F32),  # [cos | sin] rows
            pltpu.VMEM((1, m, _rope_heads(n3) // 2, 2, d), BF16),  # packed q
            pltpu.VMEM((m, 1, 2, d), BF16),  # packed k and v
            pltpu.SemaphoreType.DMA((3,)),
        ]
    return scratch


def _scoped(m, h, n1, n3, slots1) -> tuple[list, list]:
    """A tail call's VMEM of its two phases, which `pl.run_scoped` lays over
    each other: the first weight's prefix + ring, then the tail weight (held
    whole) and its accumulator."""
    rows1, rows3 = fp8_stream._tile_rows(h, n1), fp8_stream._tile_rows(h, n3)
    return [pltpu.VMEM((slots1, rows1, n1), FP8)], [
        pltpu.VMEM((h // rows3, rows3, n3), FP8),
        pltpu.VMEM((m, n3), F32),
    ]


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
    n3: int | None = None,
    max_vmem: int | None = None,
    rope: bool = False,
):
    """(rows1, tiles1, rows2, tiles2, prefix, vmem_bytes) of one call, its
    prefix sized to max_vmem (default `_max_vmem_bytes(m)`); with
    out_parts, tiles2 counts the down weight's column-chunk copies.

    A plain matmul (n2 None) holds its whole weight; a gated MLP holds as
    many gate|up tiles as fit max_vmem beside the rest of its
    scratch and `_vmem_headroom`, and leaves `_NBUF` gate|up tiles to
    stream after the prefix. A tail linear (n3) holds its whole weight in
    the VMEM the gate|up tiles leave.
    """
    rows1 = fp8_stream._tile_rows(h, n1)
    tiles1 = h // rows1
    tile1 = _vmem_bytes([pltpu.VMEM((1, rows1, n1), FP8)])
    # The norm weight's dtype is the caller's: count it as F32.
    scratch = _scratch(n, m, h, n1, n2, kx, 0, F32, out_parts, n3, rope)
    fixed = _vmem_bytes(scratch) + _vmem_headroom(m, h)
    if n2 is None:
        return rows1, tiles1, 0, 0, tiles1, fixed + tiles1 * tile1
    inter = n1 // 2
    rows2 = fp8_stream._tile_rows(inter, n2)
    max_vmem = _max_vmem_bytes(m) if max_vmem is None else max_vmem
    prefix = min((max_vmem - fixed) // tile1, tiles1 - _NBUF)
    if max_prefix is not None:
        prefix = min(prefix, max_prefix)
    prefix = max(prefix, 0)
    slots = max(prefix, _NBUF)
    tiles2 = inter // rows2
    if out_parts:
        tiles2 = n * (inter // _part_rows(inter, h // n, rows2))
    phases = [slots * tile1]
    if n3 is not None:
        phases.append(_vmem_bytes(_scoped(m, h, n1, n3, 0)[1]))
    return rows1, tiles1, rows2, tiles2, prefix, fixed + max(phases)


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
    n3: int | None = None,
    rope: bool = False,
) -> bool:
    """Whether one call takes m rows of hidden size h over n ranks, into an
    FP8 [h, n1] matmul or, given n2, a gated MLP with a [h, n1] gate|up and a
    [n1 / 2, n2] down weight (given out_parts, n2 = h), after (given kx) a
    front [kx, h] FP8 linear and followed (given n3, with out_parts) by a
    tail [h, n3] FP8 linear: the all-reduce's geometry at m padded to whole
    bf16 row tiles, at most fp8_stream.MAX_ROWS rows, lane-aligned weights
    and a VMEM plan under _MAX_VMEM_BYTES; given rope, the tail is a qkv
    projection of an even number of q heads, one k and one v head of 128
    whose rows the call rotates into RPA v3's packed inputs."""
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
    if n3 is not None and not (out_parts and n3 % lanes == 0):
        return False
    if rope and not (
        n3 is not None
        and n3 % rope_inputs.HEAD_DIM == 0
        and _rope_heads(n3) >= 2
        and rope_inputs.supports_heads(_rope_heads(n3), 1, rope_inputs.HEAD_DIM)
        and mp % _ROPE_ROWS == 0
    ):
        return False
    plan = _plan(
        mp,
        h,
        n1,
        n2,
        kx=kx,
        n=n,
        out_parts=out_parts,
        n3=n3,
        max_vmem=_MAX_VMEM_BYTES,
        rope=rope,
    )
    return plan[-1] <= _MAX_VMEM_BYTES


def _operands_supported(
    n, x, norm_w, w1, s1, w2, s2, wx, sx, out_parts, tail, cos_sin
) -> bool:
    m = x.shape[0]
    h = norm_w.shape[0]
    n1 = w1.shape[1]
    n2 = None if w2 is None else w2.shape[1]
    weights = [(h, w1, s1)] + ([] if w2 is None else [(n1 // 2, w2, s2)])
    kx = None
    if wx is not None:
        kx = x.shape[1]
        weights.append((kx, wx, sx))
    n3 = None
    if tail is not None:
        norm_w3, w3, s3 = tail
        n3 = w3.shape[1]
        weights.append((h, w3, s3))
        if norm_w3.shape != (h,) or norm_w3.dtype != norm_w.dtype or w2 is None:
            return False
    rope = cos_sin is not None
    if rope and not (
        cos_sin.shape == (m, rope_inputs.HEAD_DIM)
        and jnp.issubdtype(cos_sin.dtype, jnp.floating)
    ):
        return False
    return (
        x.dtype == BF16
        and norm_w.shape == (h,)
        and (wx is None or wx.shape[1] == h)
        and (wx is not None or x.shape[1] == h)
        and all(fp8_stream._weight_supported(k, w, s) for k, w, s in weights)
        and supports(n, m, h, n1, n2, kx, out_parts, n3, rope)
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


def _add_norm_quant(total_v, res_v, nw_v, xq_v, xs_v, eps):
    """residual += the all-reduced sum (rounded to bf16, in res_v), then the
    RMSNorm of it, quantized per row into xq_v / xs_v."""
    r = (total_v[...].astype(F32) + res_v[...].astype(F32)).astype(BF16)
    res_v[...] = r
    y = r.astype(F32)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=1, keepdims=True) + eps)
    y = (y * _row(nw_v).astype(F32)).astype(BF16)
    xq_v[...], xs_v[...] = fp8_stream._quantize_rows(y)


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
    slots1,
    rows3,
    tiles3,
    scoped,
    chips,
    rope,
):
    gated = tiles2 > 0
    tail = tiles3 > 0
    x_hbm, res_hbm, nw_hbm, s1_hbm, w1_hbm = refs[:5]
    n_in = 5
    if gated:
        s2_hbm, w2_hbm = refs[5:7]
        n_in = 7
    if kx:
        sx_hbm, wx_hbm = refs[n_in : n_in + 2]
        n_in += 2
    if tail:
        nw3_hbm, s3_hbm, w3_hbm = refs[n_in : n_in + 3]
        n_in += 3
    cs_hbm = q_hbm = kv_hbm = out_hbm = None
    if rope:
        cs_hbm = refs[n_in]
        q_hbm, kv_hbm, res_out_hbm = refs[n_in + 1 : n_in + 4]
        scratch = refs[n_in + 4 :]
    else:
        out_hbm, res_out_hbm = refs[n_in : n_in + 2]
        scratch = refs[n_in + 2 :]
    ar, scratch = scratch[:7], scratch[7:]
    total_v, res_v, nw_v, s1_v, o_v, io_sem, xq_v, xs_v = scratch[:8]
    scratch = scratch[8:]
    # The weight buffers: a tail call lays the first weight's and the tail
    # weight's over each other (`_scoped`), so each is set in its phase.
    bufs = {}
    if not tail:
        bufs["w1"], scratch = scratch[0], scratch[1:]
    sem1, acc1 = scratch[:2]
    scratch = scratch[2:]
    if gated:
        (s2_v, hq_v, hs_v, w2buf, sem2, acc2), scratch = scratch[:6], scratch[6:]
    if out_parts:
        (send2, send2_sem, recv2_sem, s2_sem), scratch = scratch[:4], scratch[4:]
    if kx:
        front_scratch, scratch = scratch[:9], scratch[9:]
    if tail:
        nw3_v, s3_v, tail_sem, sem3 = scratch[:4]
        scratch = scratch[4:]
    cs_v = q_v = kv_v = rope_sem = None
    if rope:
        cs_v, q_v, kv_v, rope_sem = scratch[:4]
    tiles = tiles1 + tiles2 + tiles3
    # This rank and the owners of the down weight's rank column chunks, the
    # next rank's first, the own last; read again in each `pl.run_scoped`
    # phase, whose body may not close over values of the kernel's.
    ids = {}

    def read_ids():
        ids["me"] = rank_ref[0]
        ids["owners"] = [lax.rem(ids["me"] + 1 + i, n) for i in range(n)]

    piece2 = w2buf.shape[1] if out_parts else rows2
    pieces2 = tiles2 // n

    def weight_copy(g):
        if g < tiles1:
            src, buf, sem, slot = (
                w1_hbm.at[pl.ds(g * rows1, rows1), :],
                bufs["w1"],
                sem1,
                g % slots1,
            )
        elif g < tiles1 + tiles2:
            j = g - tiles1
            if out_parts:
                i, p = divmod(j, pieces2)
                cols = pl.ds(pl.multiple_of(ids["owners"][i] * w, w), w)
                src = w2_hbm.at[pl.ds(p * piece2, piece2), cols]
            else:
                src = w2_hbm.at[pl.ds(j * rows2, rows2), :]
            buf, sem, slot = w2buf, sem2, j % _NBUF
        else:
            slot = g - tiles1 - tiles2
            src, buf, sem = w3_hbm.at[pl.ds(slot * rows3, rows3), :], bufs["w3"], sem3
        return pltpu.make_async_copy(src, buf.at[slot], sem.at[slot])

    small = [(res_hbm, res_v), (nw_hbm, nw_v), (s1_hbm, s1_v)]
    if gated and not out_parts:
        small.append((s2_hbm, s2_v))
    small = [
        pltpu.make_async_copy(s, d, io_sem.at[i]) for i, (s, d) in enumerate(small)
    ]

    def s2_chunk(i):
        cols = pl.ds(pl.multiple_of(ids["owners"][i] * w, w), w)
        return pltpu.make_async_copy(s2_hbm.at[cols], s2_v.at[i], s2_sem.at[i])

    read_ids()
    if out_parts:
        small += [s2_chunk(i) for i in range(n)]
    if tail:
        tail_small = [
            pltpu.make_async_copy(nw3_hbm, nw3_v, tail_sem.at[0]),
            pltpu.make_async_copy(s3_hbm, s3_v, tail_sem.at[1]),
        ]
        if rope:
            tail_small.append(pltpu.make_async_copy(cs_hbm, cs_v, rope_sem.at[0]))
        small += tail_small
    for c in small:
        c.start()

    started = prefix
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
        if t < tiles1 + tiles2:
            return t - tiles1 < _NBUF or t - _NBUF <= g
        return "w3" in bufs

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

    # What the phases leave to wait before the kernel exits.
    sends, res_copy, out_copy = [], None, []

    def head(w1buf):
        """The all-reduce, the residual add and RMSNorm, and the first weight's
        stream (with a gated MLP, up to its quantized activation). Leaves the
        all-reduce's sends and, without a tail, the residual's copy out."""
        nonlocal started, res_copy
        bufs["w1"] = w1buf
        read_ids()
        me = ids["me"]
        if kx:
            # The front weight streams first; the prefix copies start as its
            # ring drains, the rest once it has landed, under the all-reduce's
            # second round.
            drained = min(_NBUF, started)
            started_ar = _front(
                me,
                (x_hbm, sx_hbm, wx_hbm, *front_scratch),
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
        sends.extend(sar.finish(me, total_v, ar, started_ar, n=n, w=w, chips=chips))
        small[0].wait()
        small[1].wait()
        _add_norm_quant(total_v, res_v, nw_v, xq_v, xs_v, eps)
        if not tail:
            res_copy = pltpu.make_async_copy(res_v, res_out_hbm, io_sem.at[4])
            res_copy.start()

        for g in range(started, min(_NBUF, tiles)):
            weight_copy(g).start()
        started = max(started, min(_NBUF, tiles))
        stream(0, tiles1, rows1, xq_v, w1buf, acc1)
        small[2].wait()
        h = (acc1[...] * xs_v[...] * _row(s1_v)).astype(BF16)
        if gated:
            inter = h.shape[1] // 2
            hq_v[...], hs_v[...] = fp8_stream._quantize_rows(
                silu_and_mul_bf16(h[:, :inter], h[:, inter:])
            )
        elif not tail:
            o_v[...] = h
        if tail:
            # The tail's all-reduce reuses this one's buffers: its sends must
            # have left them (and are waited in the phase that made them).
            for c in sends:
                c.wait_send()
            sends.clear()

    def down_parts(sends, to_recv):
        """Each rank column chunk of the down projection goes to its owner as
        soon as it is done: into column chunk `me` of the owner's output (the
        next call's all-reduce starts from those, `x_parts`), or, given
        to_recv, into receive slot `me` of the owner's all-reduce. Each chunk
        accumulates the K tiles of the whole-width stream in order. Returns
        the copies of the own chunk out (none given to_recv)."""
        recv, _, _, rs_recv, _, _, _ = ar
        me, owners = ids["me"], ids["owners"]
        out_copy = []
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
            s2_chunk(i).wait()
            part = (acc2[...] * hs_v[...] * s2_v[pl.ds(i, 1), :]).astype(BF16)
            if i == n - 1:
                if to_recv:
                    recv[me] = part
                else:
                    o_v[...] = part
                    out_copy = [
                        pltpu.make_async_copy(o_v, _cols(out_hbm, me, w), io_sem.at[5])
                    ]
                    out_copy[0].start()
                continue
            send2[i] = part
            dst, dst_sem = (
                (recv.at[me], rs_recv.at[me])
                if to_recv
                else (_cols(out_hbm, me, w), recv2_sem.at[me])
            )
            copy = pltpu.make_async_remote_copy(
                send2.at[i],
                dst,
                send2_sem.at[i],
                dst_sem,
                device_id=(owners[i],),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        if not to_recv:
            for s in range(n):

                @pl.when(s != me)
                def _received():
                    dst = _cols(out_hbm, s, w)
                    pltpu.make_async_copy(dst, dst, recv2_sem.at[s]).wait_recv()

        return out_copy

    def tail_linear(w3buf, acc3):
        """The next all-reduce from the down chunks the ranks sent here, its
        residual add and RMSNorm (the tail norm weight), then the tail
        linear from its weight, whose copies the ring starts as the down
        weight's run out. Leaves its own sends in place of the first
        all-reduce's, the residual's copy out and the output's."""
        nonlocal started, res_copy, out_copy
        bufs["w3"] = w3buf
        read_ids()
        down_parts(sends, to_recv=True)
        while started < tiles:
            weight_copy(started).start()
            started += 1
        sends.extend(
            sar.finish(ids["me"], total_v, ar, (_Local(), []), n=n, w=w, chips=chips)
        )
        tail_small[0].wait()
        _add_norm_quant(total_v, res_v, nw3_v, xq_v, xs_v, eps)
        res_copy = pltpu.make_async_copy(res_v, res_out_hbm, io_sem.at[4])
        res_copy.start()
        first = tiles1 + tiles2
        for j in range(tiles3):
            wait(first + j)
            y = jax.lax.dot_general(
                xq_v[:, pl.ds(j * rows3, rows3)],
                w3buf[j],
                fp8_stream._NN,
                preferred_element_type=F32,
            )
            if j == 0:
                acc3[...] = y
            else:
                acc3[...] += y
        tail_small[1].wait()
        o_v[...] = (acc3[...] * xs_v[...] * _row(s3_v)).astype(BF16)
        if rope:
            tail_small[2].wait()
            rotate_into_attention_inputs()
            out_copy = [
                pltpu.make_async_copy(q_v, q_hbm, rope_sem.at[1]),
                pltpu.make_async_copy(kv_v, kv_hbm, rope_sem.at[2]),
            ]
        else:
            out_copy = [pltpu.make_async_copy(o_v, out_hbm, io_sem.at[5])]
        for c in out_copy:
            c.start()
        finish()

    def rotate_into_attention_inputs():
        """The tail's qkv rows (in o_v) rotated by their [cos | sin] (cs_v)
        into the packed q and kv buffers, as rope_inputs.rope_qkv_rows."""
        d = rope_inputs.HEAD_DIM
        heads = o_v.shape[1] // d - 2
        q_words, kv_words = rope_inputs.word_views(q_v, kv_v, o_v.shape[0], heads)
        first_half = lax.broadcasted_iota(jnp.int32, (_ROPE_ROWS, d), 1) < d // 2
        for r0 in range(0, o_v.shape[0], _ROPE_ROWS):
            rows = pl.ds(r0, _ROPE_ROWS)
            rope_inputs.store_rotated_rows(
                lambda h, rows=rows: o_v[rows, pl.ds(h * d, d)].astype(F32),
                cs_v[rows, :],
                first_half,
                q_words,
                kv_words,
                row0=r0,
                num_rows=_ROPE_ROWS,
                num_q_heads=heads,
            )

    def finish():
        for c in sends:
            c.wait_send()
        res_copy.wait()
        for c in out_copy:
            c.wait()

    if tail:
        pl.run_scoped(head, *scoped[0])
        pl.run_scoped(tail_linear, *scoped[1])
    else:
        head(bufs["w1"])
        if out_parts:
            out_copy = down_parts(sends, to_recv=False)
        else:
            if gated:
                stream(tiles1, tiles2, rows2, hq_v, w2buf, acc2)
                small[3].wait()
                o_v[...] = (acc2[...] * hs_v[...] * _row(s2_v)).astype(BF16)
            out_copy = [pltpu.make_async_copy(o_v, out_hbm, io_sem.at[5])]
            out_copy[0].start()
        finish()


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
    n3=None,
    chips=None,
    rope=False,
):
    rows1, tiles1, rows2, tiles2, prefix, vmem = _plan(
        m, h, n1, n2, max_prefix, kx, n, out_parts, n3, rope=rope
    )
    w = h // n
    gated = n2 is not None
    nout = n3 if n3 is not None else n2 if gated else n1
    # Peers write their chunks of out_parts' output: kept in HBM.
    parts_out = out_parts and n3 is None
    slots1 = tiles1 if not gated else max(prefix, _NBUF)
    scratch = _scratch(n, m, h, n1, n2, kx, slots1, norm_dtype, out_parts, n3, rope)
    rows3 = 0 if n3 is None else fp8_stream._tile_rows(h, n3)
    rows_x = None if kx is None else fp8_stream._tile_rows(kx, h)
    any_space = pl.BlockSpec(memory_space=pl.ANY)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    # The residual crosses attention: kept in HBM, XLA adds no copy around it.
    # So are x_parts' partials, written to HBM by the previous call's peers.
    in_specs = [hbm if x_parts else any_space, hbm, hbm, hbm, hbm]
    in_specs += [hbm, hbm] if gated else []
    in_specs += [hbm, hbm] if kx is not None else []
    in_specs += [hbm, hbm, hbm] if n3 is not None else []
    in_specs += [hbm] if rope else []
    kind = f"gated_mlp_i{n1 // 2}_n{n2}_p{prefix}" if gated else f"matmul_n{n1}"
    kind += "_scatter" if out_parts else ""
    kind += "" if n3 is None else f"_all_reduce_matmul_n{n3}"
    kind += "_rope" if rope else ""
    front = "" if kx is None else f"matmul_k{kx}_"
    front += "parts_" if x_parts else ""
    if rope:
        assert n3 is not None, "only a tail linear's output is rotated"
        d = rope_inputs.HEAD_DIM
        out_shape = (
            jax.ShapeDtypeStruct((1, m, _rope_heads(n3) // 2, 2, d), BF16),
            jax.ShapeDtypeStruct((m, 1, 2, d), BF16),
        )
        out_specs = (any_space, any_space)
    elif parts_out:
        out_shape, out_specs = (pltpu.MemorySpace.HBM((m, nout), BF16),), (hbm,)
    else:
        out_shape, out_specs = (jax.ShapeDtypeStruct((m, nout), BF16),), (any_space,)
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
            slots1=slots1,
            rows3=rows3,
            tiles3=0 if n3 is None else h // rows3,
            scoped=None if n3 is None else _scoped(m, h, n1, n3, slots1),
            chips=chips,
            rope=rope,
        ),
        out_shape=out_shape + (pltpu.MemorySpace.HBM((m, h), BF16),),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs + (hbm,),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem,
            collective_id=sar.COLLECTIVE_ID,
            # Every semaphore is balanced by construction (the tests run the
            # kernel with the checks on); the exit checks and per-ref bounds
            # checks cost ~2 us per call at 16 rows.
            disable_semaphore_checks=not _CHECKS,
            disable_bounds_checks=not _CHECKS,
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
    tail=None,
    chips=None,
    cos_sin=None,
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
    rank's calls must agree.

    Given tail = (norm_w3 [h], w3 [h, n3], s3) with out_parts, the call
    finishes that all-reduce itself and returns (linear3(rms_norm(r + u)),
    r + u), with r the residual above, u the all-reduced MLP output and
    linear3 the per-channel FP8 matmul by w3: the next layer's first call,
    whose weight streams once the down weight has.

    Given cos_sin ([m, 128], the `[cos | sin]` rows of the tokens) with a
    tail qkv projection (q heads, one k head, one v head of 128), returns
    (q, kv, r + u) in place of linear3's output: q and k rotated as
    `rope_inputs.rope_qkv_rows` rotates them, in its packed layouts.

    chips[r] is the chip of rank r (mesh index), if known: with two ranks
    per chip, the all-reduces gather by chip (`sar.finish`)."""
    if x_parts and wx is not None:
        raise ValueError("x_parts takes no front weight")
    if cos_sin is not None and tail is None:
        raise ValueError("cos_sin rotates a tail linear's output")
    if not _operands_supported(
        n, x, norm_w, w1, s1, w2, s2, wx, sx, out_parts, tail, cos_sin
    ):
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
    rope = cos_sin is not None
    if mp != m:
        pad = ((0, mp - m), (0, 0))
        x, residual = jnp.pad(x, pad), jnp.pad(residual, pad)
        if rope:
            cos_sin = jnp.pad(cos_sin, pad)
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
    n3 = None
    if tail is not None:
        norm_w3, w3, s3 = tail
        n3 = w3.shape[1]
        weights += [pin(norm_w3), pin(s3.astype(F32)), pin(w3)]
    if rope:
        weights.append(pin(cos_sin.astype(F32)))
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
        n3,
        chips,
        rope,
    )
    *outs, res = call(
        rank.reshape((1,)).astype(jnp.int32),
        pin(x) if x_parts else x,
        pin(residual),
        pin(norm_w),
        *weights,
    )
    if rope:
        q, kv = outs
        return (q, kv, res) if mp == m else (q[:, :m], kv[:m], res[:m])
    (out,) = outs
    return (out, res) if mp == m else (out[:m], res[:m])
