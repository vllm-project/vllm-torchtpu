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
"""bf16 LM head for few rows: stream the ``[vocab, hidden]`` weight once.

A decode logits call (spec-decode verify rows, DSpark draft rows) is a pass
over the rank's whole vocab shard with a handful of activation rows, bound by
the weight read. The weight goes through a ring of `SLOTS` VMEM buffers of
`CHUNK_ROWS` vocab rows with `SLOTS - 1` DMAs in flight; each chunk is
contracted transposed against every row at once (bf16 x bf16 on the MXU, f32
accumulation, rounded to the output dtype once) and its output columns leave
by DMA while the next chunks stream in.

`lm_head_logits_all_to_all` is the same pass with an all-to-all of its row
blocks fused in: each chunk's row block ``d`` goes to mesh index ``d``.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce as ar

# Vocab rows per weight chunk and ring depth: 512 x 4 streamed a 25008 x 6144
# shard in 93-98 us at 16-96 rows on tpu7x (XLA's matmul: 117-137 us); deeper
# rings and 256/384/768-row chunks were no faster.
CHUNK_ROWS = 512
SLOTS = 4
# The most rows a call streams (measured on tpu7x up to 256 rows, where the
# chunk dot still hides under its weight DMA).
MAX_ROWS = 256
# Output chunks in flight (staging buffers).
OUT_SLOTS = 2
# VMEM left to the compiler beside a call's buffers.
VMEM_HEADROOM = 8 << 20


def _tail(vocab: int) -> int:
    return vocab % CHUNK_ROWS


def vmem_bytes(rows: int, hidden: int, vocab: int) -> int:
    """VMEM a call's buffers take (also the all-to-all form's)."""
    tail = _tail(vocab) or 16  # unused (16 rows) when there is no tail
    return (
        rows * hidden * 2  # activation rows (bf16)
        + (SLOTS * CHUNK_ROWS + tail) * hidden * 2  # weight ring + tail chunk
        + (OUT_SLOTS * CHUNK_ROWS + tail) * rows * 2  # output staging
        + rows * CHUNK_ROWS * 4  # f32 product
    )


def vmem_budget() -> int:
    """This TPU's VMEM capacity less `VMEM_HEADROOM`."""
    return pltpu.get_tpu_info().vmem_capacity_bytes - VMEM_HEADROOM


def fits(rows: int, hidden: int, vocab: int, budget: int) -> bool:
    """Whether a ``rows``-row call's buffers fit ``budget`` bytes of VMEM."""
    return (
        0 < rows <= MAX_ROWS
        and vocab >= CHUNK_ROWS
        and vmem_bytes(rows, hidden, vocab) <= budget
    )


def _dot(x, w):
    return lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _stream(x_ref, w_hbm, buf, tbuf, sem, tsem, vocab, emit):
    """Walk the weight in `CHUNK_ROWS`-row chunks (the last one the tail),
    calling ``emit(c, cols, logits)`` per chunk: ``c`` its index (traced for
    full chunks, the Python int ``full`` for the tail), ``cols`` its output
    column slice, ``logits`` the f32 product."""
    ch, ns = CHUNK_ROWS, SLOTS
    full, tail = vocab // ch, _tail(vocab)

    def copy(c, slot):
        rows = pl.ds(pl.multiple_of(c * ch, ch), ch)
        return pltpu.make_async_copy(w_hbm.at[rows], buf.at[slot], sem.at[slot])

    tcopy = None
    if tail:
        tcopy = pltpu.make_async_copy(w_hbm.at[pl.ds(full * ch, tail)], tbuf, tsem)
    for c in range(min(ns - 1, full)):
        copy(c, c).start()
    if tail and full < ns - 1:
        tcopy.start()

    def body(c, carry):
        slot = lax.rem(c, ns)
        copy(c, slot).wait()
        nxt = c + ns - 1

        @pl.when(nxt < full)
        def _():
            copy(nxt, lax.rem(nxt, ns)).start()

        if tail and full >= ns - 1:

            @pl.when(nxt == full)
            def _():
                tcopy.start()

        emit(c, pl.ds(pl.multiple_of(c * ch, ch), ch), _dot(x_ref[...], buf[slot]))
        return carry

    lax.fori_loop(0, full, body, 0)
    if tail:
        tcopy.wait()
        emit(full, pl.ds(full * ch, tail), _dot(x_ref[...], tbuf[...]))


def _scratch(rows, hidden, vocab, dtype, stage_shape):
    tail = _tail(vocab) or 16  # unused (16 rows) when there is no tail
    return [
        pltpu.VMEM((SLOTS, CHUNK_ROWS, hidden), dtype),
        pltpu.VMEM((tail, hidden), dtype),
        pltpu.VMEM((OUT_SLOTS, *stage_shape, CHUNK_ROWS), dtype),
        pltpu.VMEM((*stage_shape, tail), dtype),
        pltpu.SemaphoreType.DMA((SLOTS,)),
        pltpu.SemaphoreType.DMA(()),
    ]


def lm_head_logits(x: jax.Array, w: jax.Array, interpret=False) -> jax.Array:
    """``x [rows, hidden] @ w[vocab, hidden].T`` -> ``[rows, vocab]`` in x's
    dtype (`fits` must hold)."""
    rows, hidden = x.shape
    vocab = w.shape[0]
    full, tail = vocab // CHUNK_ROWS, _tail(vocab)

    def kernel(x_ref, w_hbm, o_hbm, buf, tbuf, stage, tstage, sem, tsem, osem):
        def out_copy(c, s, cols):
            return pltpu.make_async_copy(stage.at[s], o_hbm.at[:, cols], osem.at[s])

        tail_out = None
        if tail:
            tail_out = pltpu.make_async_copy(
                tstage, o_hbm.at[:, pl.ds(full * CHUNK_ROWS, tail)], osem.at[OUT_SLOTS]
            )

        def emit(c, cols, logits):
            if isinstance(c, int):  # the tail chunk
                tstage[...] = logits.astype(tstage.dtype)
                tail_out.start()
                return
            s = lax.rem(c, OUT_SLOTS)

            @pl.when(c >= OUT_SLOTS)
            def _():
                prev = pl.ds(
                    pl.multiple_of((c - OUT_SLOTS) * CHUNK_ROWS, CHUNK_ROWS), CHUNK_ROWS
                )
                out_copy(c - OUT_SLOTS, s, prev).wait()

            stage[s] = logits.astype(stage.dtype)
            out_copy(c, s, cols).start()

        _stream(x_ref, w_hbm, buf, tbuf, sem, tsem, vocab, emit)
        for c in range(max(full - OUT_SLOTS, 0), full):
            out_copy(c, c % OUT_SLOTS, pl.ds(c * CHUNK_ROWS, CHUNK_ROWS)).wait()
        if tail:
            tail_out.wait()

    return pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((rows, vocab), x.dtype),
        scratch_shapes=[
            *_scratch(rows, hidden, vocab, w.dtype, (rows,)),
            pltpu.SemaphoreType.DMA((OUT_SLOTS + 1,)),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes(rows, hidden, vocab) + VMEM_HEADROOM,
        ),
        name="lm_head_stream",
        interpret=interpret,
    )(x, w)


def lm_head_logits_all_to_all(
    x: jax.Array,
    w: jax.Array,
    rank: jax.Array,
    n: int,
    gather: bool = False,
    out_cols: int | None = None,
    interpret=False,
) -> jax.Array:
    """`lm_head_logits` of ``x [n * rpr, hidden]`` on this rank's vocab shard
    ``w [vocab, hidden]`` with the all-to-all of its row blocks fused in: row
    block ``d`` (rows ``[d * rpr, (d + 1) * rpr)``) goes to mesh index ``d``
    chunk by chunk while the next chunks' weight streams in. Call inside a
    ``shard_map`` over a 1-D mesh of ``n`` ranks; ``rank`` (int32 ``[1]``) is
    this device's mesh index.

    Returns ``[n, rpr, out_cols]``: ``[s, :, :vocab]`` is rank ``s``'s logits
    of this rank's row block, what `lm_head_logits` on every rank then an
    all-to-all of its ``[n, rpr, vocab]`` output deliver (the same per-row
    dot, moved). ``gather``: every rank receives all of ``x``'s rows instead
    (an all-gather, ``rpr`` = rows). ``out_cols`` (>= vocab, default vocab)
    pads the columns; the pad columns are not written."""
    rows, hidden = x.shape
    vocab = w.shape[0]
    blocks = 1 if gather else n
    rpr = rows // blocks
    if rpr * blocks != rows:
        raise ValueError(f"{rows} rows do not split over {n} ranks")
    out_cols = out_cols or vocab
    if out_cols < vocab:
        raise ValueError(f"{out_cols} output columns for a {vocab}-row shard")
    ch = CHUNK_ROWS
    full, tail = vocab // ch, _tail(vocab)
    mesh = pl.DeviceIdType.MESH

    def kernel(
        rank_ref,
        x_ref,
        w_hbm,
        o_hbm,
        buf,
        tbuf,
        stage,
        tstage,
        sem,
        tsem,
        send_sem,
        recv_sem,
    ):
        me = rank_ref[0]

        def block(d):
            return 0 if gather else d

        def sends(src, s, cols):
            """The chunk's copies from staging ``src`` (send semaphore ``s``):
            this rank's own block, then one per peer, the i-th to me + i (no
            two ranks' i-th sends share a target)."""
            out = [
                pltpu.make_async_copy(
                    src.at[block(me)], o_hbm.at[me, :, cols], send_sem.at[s]
                )
            ]
            for step in range(1, n):
                d = lax.rem(me + step, n)
                out.append(
                    pltpu.make_async_remote_copy(
                        src.at[block(d)],
                        o_hbm.at[me, :, cols],
                        send_sem.at[s],
                        recv_sem.at[me],
                        device_id=(d,),
                        device_id_type=mesh,
                    )
                )
            return out

        def wait_sends(copies):
            copies[0].wait()
            for c in copies[1:]:
                c.wait_send()

        def chunk_cols(c):
            return pl.ds(pl.multiple_of(c * ch, ch), ch)

        def emit(c, cols, logits):
            logits = logits.astype(stage.dtype)
            if isinstance(c, int):  # the tail chunk
                for d in range(blocks):
                    tstage[d] = logits[d * rpr : (d + 1) * rpr]
                for cp in sends(tstage, OUT_SLOTS, cols):
                    cp.start()
                return
            s = lax.rem(c, OUT_SLOTS)

            @pl.when(c == 0)
            def _():
                # Every peer is in the call (its output may be written); the
                # first weight chunks are already streaming.
                barrier = pltpu.get_barrier_semaphore()
                for d in range(n):
                    pl.semaphore_signal(
                        barrier, inc=1, device_id=(d,), device_id_type=mesh
                    )
                pl.semaphore_wait(barrier, n)

            @pl.when(c >= OUT_SLOTS)
            def _():
                wait_sends(sends(stage.at[s], s, chunk_cols(c - OUT_SLOTS)))

            for d in range(blocks):
                stage[s, d] = logits[d * rpr : (d + 1) * rpr]
            for cp in sends(stage.at[s], s, cols):
                cp.start()

        _stream(x_ref, w_hbm, buf, tbuf, sem, tsem, vocab, emit)
        for c in range(max(full - OUT_SLOTS, 0), full):
            wait_sends(sends(stage.at[c % OUT_SLOTS], c % OUT_SLOTS, chunk_cols(c)))
        if tail:
            wait_sends(sends(tstage, OUT_SLOTS, pl.ds(full * ch, tail)))
        # Each peer sends one [rpr, chunk] block per chunk (staging blocks
        # stand in for their byte counts).
        for step in range(1, n):
            src = lax.rem(me + n - step, n)
            blk = stage.at[0, 0]

            def recv(i, carry, src=src, blk=blk):
                pltpu.make_async_copy(blk, blk, recv_sem.at[src]).wait()
                return carry

            lax.fori_loop(0, full, recv, 0)
            if tail:
                tblk = tstage.at[0]
                pltpu.make_async_copy(tblk, tblk, recv_sem.at[src]).wait()

    return pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        # In HBM: peers write its column slices, the tail's not 128-aligned.
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((n, rpr, out_cols), x.dtype),
        scratch_shapes=[
            *_scratch(rows, hidden, vocab, w.dtype, (blocks, rpr)),
            pltpu.SemaphoreType.DMA((OUT_SLOTS + 1,)),
            pltpu.SemaphoreType.DMA((n,)),
        ],
        compiler_params=pltpu.CompilerParams(
            # Its barrier spans every rank of the 1-D TP mesh, as the Pallas
            # TP all-reduce's does.
            collective_id=ar.COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(rows, hidden, vocab) + VMEM_HEADROOM,
        ),
        name="lm_head_stream_ag" if gather else "lm_head_stream_a2a",
        interpret=interpret,
    )(rank, x, w)
