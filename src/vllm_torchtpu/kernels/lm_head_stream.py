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
blocks fused in: each chunk's row block ``d`` goes to mesh index ``d``. Given
a per-row ``scale`` it streams an e4m3 weight instead (half the bytes): each
chunk's product is scaled as `kernels.fp8_lm_head` scales it.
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
# The e4m3 weight's: the fused all-to-all runs as long as its exchange at
# 112-288 rows on tpu7x (the 8 x 36-row verify head of a 256-token bucket).
MAX_ROWS_E4M3 = 288
# The e4m3 all-gather form's: past it the e4m3 head kernel then XLA's
# all-gather is faster (8 / 16 / 32 / 48 rows on tpu7x: -34 / -19 / 0 / +80 us).
MAX_GATHER_ROWS_E4M3 = 16
# Output chunks in flight (staging buffers).
OUT_SLOTS = 2
# VMEM left to the compiler beside a call's buffers.
VMEM_HEADROOM = 8 << 20


def _tail(vocab: int) -> int:
    return vocab % CHUNK_ROWS


def vmem_bytes(rows: int, hidden: int, vocab: int, w_bytes: int = 2) -> int:
    """VMEM a call's buffers take (also the all-to-all form's) for a weight
    of ``w_bytes`` per element."""
    tail = _tail(vocab) or 16  # unused (16 rows) when there is no tail
    # The tail buffer: a whole zero-padded chunk when the tail is whole bf16
    # sublane tiles (`lm_head_logits`, `lm_head_logits_all_to_all`), and
    # always for an e4m3 weight (`lm_head_logits_all_to_all` with a scale).
    whole = _tail(vocab) % 16 == 0 or w_bytes == 1
    tail_rows = CHUNK_ROWS if whole and _tail(vocab) else tail
    return (
        rows * hidden * 2  # activation rows (bf16)
        + (SLOTS * CHUNK_ROWS + tail_rows) * hidden * w_bytes  # weight ring + tail
        + (OUT_SLOTS * CHUNK_ROWS + tail) * rows * 2  # output staging
        + rows * CHUNK_ROWS * 4  # f32 product
    )


def vmem_budget() -> int:
    """This TPU's VMEM capacity less `VMEM_HEADROOM`."""
    return pltpu.get_tpu_info().vmem_capacity_bytes - VMEM_HEADROOM


def fits(rows: int, hidden: int, vocab: int, budget: int, w_bytes: int = 2) -> bool:
    """Whether a ``rows``-row call's buffers fit ``budget`` bytes of VMEM."""
    return (
        0 < rows <= (MAX_ROWS if w_bytes == 2 else MAX_ROWS_E4M3)
        and vocab >= CHUNK_ROWS
        and vmem_bytes(rows, hidden, vocab, w_bytes) <= budget
    )


def _dot(x, w):
    return lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _stream(
    x_ref, w_hbm, buf, tbuf, sem, tsem, vocab, emit, pad_tail=False, zero_tail=True
):
    """Walk the weight in `CHUNK_ROWS`-row chunks (the last one the tail),
    calling ``emit(c, cols, logits)`` per chunk: ``c`` its index (traced for
    full chunks, the Python int ``full`` for the tail), ``cols`` its output
    column slice, ``logits`` the f32 product. ``pad_tail``: ``tbuf`` is a
    whole chunk whose rows past the tail are zeroed, so the tail's product
    and column slice are a whole chunk wide (zero columns past the vocab);
    with ``zero_tail`` False those rows are left as they are and ``emit``
    must mask the tail's columns past the vocab."""
    ch, ns = CHUNK_ROWS, SLOTS
    full, tail = vocab // ch, _tail(vocab)
    if pad_tail and zero_tail and tail:
        tbuf[pl.ds(tail, ch - tail), :] = jnp.zeros(
            (ch - tail, tbuf.shape[1]), tbuf.dtype
        )

    def copy(c, slot):
        rows = pl.ds(pl.multiple_of(c * ch, ch), ch)
        return pltpu.make_async_copy(w_hbm.at[rows], buf.at[slot], sem.at[slot])

    tcopy = None
    if tail:
        dst = tbuf.at[pl.ds(0, tail)] if pad_tail else tbuf
        tcopy = pltpu.make_async_copy(w_hbm.at[pl.ds(full * ch, tail)], dst, tsem)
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
        emit(
            full,
            pl.ds(full * ch, ch if pad_tail else tail),
            _dot(x_ref[...], tbuf[...]),
        )


def _scratch(rows, hidden, vocab, dtype, stage_shape, pad_tail=False):
    tail = _tail(vocab) or 16  # unused (16 rows) when there is no tail
    return [
        pltpu.VMEM((SLOTS, CHUNK_ROWS, hidden), dtype),
        pltpu.VMEM((CHUNK_ROWS if pad_tail else tail, hidden), dtype),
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
    # The tail as a zero-padded whole chunk (the fused all-to-all's form, so
    # both give a row the same dot) when it is whole bf16 sublane tiles.
    pad = bool(tail) and tail % 16 == 0

    def kernel(x_ref, w_hbm, o_hbm, buf, tbuf, stage, tstage, sem, tsem, osem):
        def out_copy(c, s, cols):
            return pltpu.make_async_copy(stage.at[s], o_hbm.at[:, cols], osem.at[s])

        tail_out = None
        if tail:
            tail_out = pltpu.make_async_copy(
                tstage, o_hbm.at[:, pl.ds(full * CHUNK_ROWS, tail)], osem.at[OUT_SLOTS]
            )

        def emit(c, cols, logits):
            if isinstance(c, int):  # the tail chunk (a whole chunk when padded)
                tstage[...] = logits[:, :tail].astype(tstage.dtype)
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

        _stream(x_ref, w_hbm, buf, tbuf, sem, tsem, vocab, emit, pad_tail=pad)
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
            *_scratch(rows, hidden, vocab, w.dtype, (rows,), pad_tail=pad),
            pltpu.SemaphoreType.DMA((OUT_SLOTS + 1,)),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes(rows, hidden, vocab) + VMEM_HEADROOM,
        ),
        name="lm_head_stream",
        interpret=interpret,
    )(x, w)


def padded_vocab(vocab: int) -> int:
    """Output columns of `lm_head_logits_all_to_all`: whole chunks."""
    return pl.cdiv(vocab, CHUNK_ROWS) * CHUNK_ROWS


def a2a_vmem_bytes(
    rows_out: int, rows: int, hidden: int, vocab: int, w_bytes: int = 2
) -> int:
    """VMEM of a `lm_head_logits_all_to_all` call delivering ``rows_out``
    rows (from every rank) on each rank (an e4m3 weight's call: ``w_bytes``
    1 and its padded scale row)."""
    vp = padded_vocab(vocab)
    scale = 0 if w_bytes == 2 else 8 * vp * 4  # [1, vp] f32, 8 sublanes
    return vmem_bytes(rows, hidden, vocab, w_bytes) + rows_out * vp * 2 + scale


def fits_all_to_all(
    rows_out: int, rows: int, hidden: int, vocab: int, budget: int, w_bytes: int = 2
) -> bool:
    """Whether a fused call fits ``budget`` bytes of VMEM (a bf16 tail must
    be a whole number of sublane tiles: it is zero-padded to a chunk; an
    e4m3 tail's columns are masked instead) and an e4m3 all-gather form
    (``rows_out`` past ``rows``) is within `MAX_GATHER_ROWS_E4M3`."""
    gather = rows_out > rows
    return (
        fits(rows, hidden, vocab, budget, w_bytes)
        and (w_bytes == 2 or not gather or rows <= MAX_GATHER_ROWS_E4M3)
        and (w_bytes == 1 or _tail(vocab) % 16 == 0)
        and a2a_vmem_bytes(rows_out, rows, hidden, vocab, w_bytes) <= budget
    )


def lm_head_logits_all_to_all(
    x: jax.Array,
    w: jax.Array,
    rank: jax.Array,
    n: int,
    gather: bool = False,
    scale: jax.Array | None = None,
    interpret=False,
) -> jax.Array:
    """`lm_head_logits` of ``x [n * rpr, hidden]`` on this rank's vocab shard
    ``w [vocab, hidden]`` with the all-to-all of its row blocks fused in: row
    block ``d`` (rows ``[d * rpr, (d + 1) * rpr)``) goes to mesh index ``d``
    chunk by chunk while the next chunks' weight streams in. Call inside a
    ``shard_map`` over a 1-D mesh of ``n`` ranks; ``rank`` (int32 ``[1]``) is
    this device's mesh index.

    Returns ``[n, rpr, padded_vocab(vocab)]``: ``[s, :, :vocab]`` is rank
    ``s``'s logits of this rank's row block, what `lm_head_logits` on every
    rank then an all-to-all of its ``[n, rpr, vocab]`` output deliver (the
    same per-row dot, moved); the pad columns are 0. ``gather``: every rank
    receives all of ``x``'s rows instead (an all-gather, ``rpr`` = rows).

    ``scale``: ``w`` is e4m3 and ``scale`` (f32 ``[1, padded_vocab(vocab)]``,
    the per-row scale of `kernels.fp8_lm_head` zero-padded) multiplies each
    chunk's f32 product before rounding, as that kernel does.

    Peers write into a VMEM receive buffer (the same scratch offset on every
    rank), which goes to the output in HBM once every chunk has arrived."""
    rows, hidden = x.shape
    vocab = w.shape[0]
    blocks = 1 if gather else n
    rpr = rows // blocks
    if rpr * blocks != rows:
        raise ValueError(f"{rows} rows do not split over {n} ranks")
    fp8 = scale is not None
    if not fp8 and _tail(vocab) % 16:
        raise ValueError(f"a {vocab}-row shard's tail is not whole sublane tiles")
    ch = CHUNK_ROWS
    chunks = pl.cdiv(vocab, ch)
    vp = chunks * ch
    if fp8 and scale.shape != (1, vp):
        raise ValueError(f"scale {scale.shape} is not [1, {vp}]")
    mesh = pl.DeviceIdType.MESH
    tail = _tail(vocab)

    def kernel(rank_ref, x_ref, w_hbm, *refs):
        # An e4m3 call's scale row follows the weight.
        s_ref, refs = (refs[0], refs[1:]) if fp8 else (None, refs)
        o_hbm, buf, tbuf, stage, recv, sem, tsem, send_sem, recv_sem, out_sem = refs
        me = rank_ref[0]

        def block(d):
            return 0 if gather else d

        def cols(c):
            start = c * ch if isinstance(c, int) else pl.multiple_of(c * ch, ch)
            return pl.ds(start, ch)

        def when(cond, fn):
            """`pl.when` for a traced chunk index, plain Python for the tail's."""
            if isinstance(cond, bool):
                if cond:
                    fn()
            else:
                pl.when(cond)(fn)

        def sends(c):
            """Chunk ``c``'s copies from its staging slot: this rank's own
            block, then one per peer, the i-th to me + i (no two ranks' i-th
            sends share a target)."""
            s = c % OUT_SLOTS if isinstance(c, int) else lax.rem(c, OUT_SLOTS)
            src = stage.at[s]
            dst = recv.at[me, :, cols(c)]
            out = [pltpu.make_async_copy(src.at[block(me)], dst, send_sem.at[s])]
            for step in range(1, n):
                d = lax.rem(me + step, n)
                out.append(
                    pltpu.make_async_remote_copy(
                        src.at[block(d)],
                        dst,
                        send_sem.at[s],
                        recv_sem.at[me],
                        device_id=(d,),
                        device_id_type=mesh,
                    )
                )
            return out

        def wait_sends(c):
            copies = sends(c)
            copies[0].wait()
            for cp in copies[1:]:
                cp.wait_send()

        def barrier():
            # Every peer is in the call (its receive buffer may be written);
            # the first weight chunks are already streaming.
            sem_ = pltpu.get_barrier_semaphore()
            for d in range(n):
                pl.semaphore_signal(sem_, inc=1, device_id=(d,), device_id_type=mesh)
            pl.semaphore_wait(sem_, n)

        def emit(c, chunk_cols, logits):
            if fp8:
                logits = logits * s_ref[:, chunk_cols]
                if isinstance(c, int) and tail:
                    # The tail chunk's weight rows past the vocab are stale.
                    col = lax.broadcasted_iota(jnp.int32, logits.shape, 1)
                    logits = jnp.where(col < tail, logits, 0.0)
            logits = logits.astype(stage.dtype)
            s = c % OUT_SLOTS if isinstance(c, int) else lax.rem(c, OUT_SLOTS)
            when(c == 0, barrier)
            when(c >= OUT_SLOTS, lambda: wait_sends(c - OUT_SLOTS))
            for d in range(blocks):
                stage[s, d] = logits[d * rpr : (d + 1) * rpr]
            for cp in sends(c):
                cp.start()

        _stream(
            x_ref,
            w_hbm,
            buf,
            tbuf,
            sem,
            tsem,
            vocab,
            emit,
            pad_tail=True,
            zero_tail=not fp8,
        )
        for c in range(max(chunks - OUT_SLOTS, 0), chunks):
            wait_sends(c)
        # Each peer sends one [rpr, chunk] block per chunk (a staging block
        # stands in for its byte count).
        blk = stage.at[0, 0]
        for step in range(1, n):
            src = lax.rem(me + n - step, n)

            def wait_recv(i, carry, src=src):
                pltpu.make_async_copy(blk, blk, recv_sem.at[src]).wait()
                return carry

            lax.fori_loop(0, chunks, wait_recv, 0)
        out = pltpu.make_async_copy(recv, o_hbm, out_sem.at[0])
        out.start()
        out.wait()

    w_bytes = 1 if fp8 else 2
    return pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            *([pl.BlockSpec(memory_space=pltpu.VMEM)] if fp8 else []),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((n, rpr, vp), x.dtype),
        scratch_shapes=[
            pltpu.VMEM((SLOTS, ch, hidden), w.dtype),
            pltpu.VMEM((ch if _tail(vocab) else 16, hidden), w.dtype),
            pltpu.VMEM((OUT_SLOTS, blocks, rpr, ch), x.dtype),
            pltpu.VMEM((n, rpr, vp), x.dtype),
            pltpu.SemaphoreType.DMA((SLOTS,)),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA((OUT_SLOTS,)),
            pltpu.SemaphoreType.DMA((n,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        compiler_params=pltpu.CompilerParams(
            # Its barrier spans every rank of the 1-D TP mesh, as the Pallas
            # TP all-reduce's does.
            collective_id=ar.COLLECTIVE_ID,
            vmem_limit_bytes=a2a_vmem_bytes(n * rpr, rows, hidden, vocab, w_bytes)
            + VMEM_HEADROOM,
        ),
        name=("fp8_" if fp8 else "")
        + ("lm_head_stream_ag" if gather else "lm_head_stream_a2a"),
        interpret=interpret,
    )(rank, x, w, *([scale] if fp8 else []))
