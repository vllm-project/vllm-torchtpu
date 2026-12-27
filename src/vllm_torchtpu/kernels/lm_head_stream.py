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
over the rank's whole vocab shard with a handful of activation rows. The
weight goes through VMEM in ``BLOCK_V``-row tiles, each contracted
transposed against every row at once (bf16 x bf16 on the MXU, f32
accumulation, rounded to the output dtype once), so the weight is read from
HBM exactly once per call.

`lm_head_logits_slots` writes the DSpark Markov kernel's layout directly
(``kernels/collectives/markov_argmax.py``): slot-major ``[k, rp, vp]`` with
pad columns at -inf and pad rows 0, which otherwise takes three XLA
relayouts of the request-major logits.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Vocab rows per weight tile, largest first: each divides the DSpark Markov
# kernel's padded shard width (7 x 3584). The largest whose buffers fit the
# VMEM budget is used; at a 6144 hidden size that is 1792 rows (2 x 22 MB of
# weight tiles) up to ~300 rows. Smaller tiles do not beat XLA's matmul
# (512 rows: 115 -> 118 us at 16 x 6144 @ 25008 x 6144, tpu7x).
BLOCKS_V = (1792, 896)
# The most rows a call streams: the largest row count measured to win
# (448 rows: 178 -> 137 us at a 6144 hidden size, tpu7x); past it the matmul
# turns MXU-bound and XLA's tiling is the better one.
MAX_ROWS = 512
# The most rows `lm_head_logits_all_to_all` streams when they are picked from
# at most MAX_ROWS rows (the split verify head picks up to
# max_num_batched_tokens + max_num_seqs rows): its sends still hide under the
# weight stream, which XLA's matmul followed by a separate all-to-all cannot do.
A2A_MAX_ROWS = 1024
# VMEM left to the compiler beside a call's buffers.
VMEM_HEADROOM = 8 << 20


def _vmem_bytes(rows: int, hidden: int, bv: int, out_rows: int) -> int:
    return (
        2 * rows * hidden * 2  # activation rows (bf16)
        + 2 * bv * hidden * 2  # weight tiles (bf16)
        + 2 * out_rows * bv * 2  # output tiles (bf16)
        + rows * bv * 4  # f32 product
    )


def vmem_budget() -> int:
    """This TPU's VMEM capacity less `VMEM_HEADROOM`."""
    return pltpu.get_tpu_info().vmem_capacity_bytes - VMEM_HEADROOM


def block_v(rows: int, hidden: int, budget: int, out_rows: int | None = None):
    """The largest `BLOCKS_V` tile whose buffers fit ``budget`` bytes, or None
    when none does (the call cannot stream)."""
    for bv in BLOCKS_V:
        if _vmem_bytes(rows, hidden, bv, out_rows or rows) <= budget:
            return bv
    return None


def _dot(x, w):
    return jax.lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _logits_kernel(x_ref, w_ref, o_ref):
    o_ref[...] = _dot(x_ref[...], w_ref[...]).astype(o_ref.dtype)


def lm_head_logits(x: jax.Array, w: jax.Array, bv: int, interpret=False) -> jax.Array:
    """``x [rows, hidden] @ w[vocab, hidden].T`` -> ``[rows, vocab]`` in x's
    dtype, the weight in ``bv``-row tiles (`block_v`)."""
    rows, hidden = x.shape
    vocab = w.shape[0]
    bv = min(bv, vocab)
    return pl.pallas_call(
        _logits_kernel,
        grid=(pl.cdiv(vocab, bv),),
        in_specs=[
            pl.BlockSpec((rows, hidden), lambda j: (0, 0)),
            pl.BlockSpec((bv, hidden), lambda j: (j, 0)),
        ],
        out_specs=pl.BlockSpec((rows, bv), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((rows, vocab), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_vmem_bytes(rows, hidden, bv, rows) + VMEM_HEADROOM,
        ),
        name="lm_head_stream",
        interpret=interpret,
    )(x, w)


def _slots_kernel(x_ref, w_ref, o_ref, acc_ref, *, k: int, rows: int, vs: int):
    bv = w_ref.shape[0]
    acc = _dot(x_ref[...], w_ref[...])
    # 128-column chunks, so a slot's rows (request r's slot s is row r * k + s
    # of the request-major x) are one strided load from a 128-wide buffer.
    lanes = acc_ref.shape[2]
    for c in range(bv // lanes):
        acc_ref[c] = acc[:, c * lanes : (c + 1) * lanes]
    col = pl.program_id(0) * bv + jax.lax.broadcasted_iota(jnp.int32, (rows, lanes), 1)
    rp = o_ref.shape[1]
    for s in range(k):
        for c in range(bv // lanes):
            v = acc_ref[c, pl.ds(s, rows, stride=k), :]
            o_ref[s, :rows, c * lanes : (c + 1) * lanes] = jnp.where(
                col + c * lanes < vs, v, -jnp.inf
            ).astype(o_ref.dtype)
        if rp > rows:
            o_ref[s, rows:, :] = jnp.zeros((rp - rows, bv), o_ref.dtype)


def lm_head_logits_slots(
    x: jax.Array,
    w: jax.Array,
    k: int,
    rp: int,
    vp: int,
    bv: int,
    interpret=False,
) -> jax.Array:
    """Logits of the request-major rows ``x [rows * k, hidden]`` against
    ``w [vs, hidden]`` as ``[k, rp, vp]``: ``out[s, r] = x[r * k + s] @ w.T``,
    columns ``>= vs`` -inf, rows ``>= rows`` 0."""
    m, hidden = x.shape
    vs = w.shape[0]
    rows = m // k
    assert rows * k == m and rp >= rows and vp >= vs, (m, k, rp, vs, vp)
    bv = min(bv, vp)
    assert vp % bv == 0, (vp, bv)
    last_w = pl.cdiv(vs, bv) - 1
    return pl.pallas_call(
        functools.partial(_slots_kernel, k=k, rows=rows, vs=vs),
        grid=(vp // bv,),
        in_specs=[
            pl.BlockSpec((m, hidden), lambda j: (0, 0)),
            # A tile wholly past the weight's rows (vp - vs >= bv) re-reads
            # the last one: its columns are all pad, written as -inf.
            pl.BlockSpec((bv, hidden), lambda j: (jnp.minimum(j, last_w), 0)),
        ],
        out_specs=pl.BlockSpec((k, rp, bv), lambda j: (0, 0, j)),
        out_shape=jax.ShapeDtypeStruct((k, rp, vp), x.dtype),
        scratch_shapes=[pltpu.VMEM((bv // 128, m, 128), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_vmem_bytes(m, hidden, bv, k * rp) + VMEM_HEADROOM,
        ),
        name="lm_head_stream_slots",
        interpret=interpret,
    )(x, w)


# Staging slots: a slot's sends get two tiles' weight streams to finish.
_A2A_SLOTS = 2


def a2a_out_rows(rows: int) -> int:
    """The output rows `block_v` should size a fused call's tiles for: its
    staging holds `_A2A_SLOTS` tiles of every row, where `_vmem_bytes`
    counts two output tiles of ``out_rows``."""
    return _A2A_SLOTS * rows // 2


def a2a_padded_vocab(vocab: int, bv: int) -> int:
    """Output columns of `lm_head_logits_all_to_all`: whole weight tiles."""
    bv = min(bv, pl.cdiv(vocab, 128) * 128)
    return pl.cdiv(vocab, bv) * bv


def lm_head_logits_all_to_all(
    x: jax.Array,
    w: jax.Array,
    rank: jax.Array,
    bv: int,
    *,
    n: int,
    collective_id: int,
    interpret=False,
) -> jax.Array:
    """`lm_head_logits` of ``x [rows, hidden]`` on this rank's vocab shard
    ``w [vocab, hidden]`` with the all-to-all of its row blocks fused in: row
    block ``d`` (rows ``[d * rows / n, (d + 1) * rows / n)``) goes to mesh
    index ``d`` as each vocab tile comes off the MXU, while the next tiles'
    weight streams in. Call inside a ``shard_map`` over a 1-D mesh of ``n``
    ranks; ``rank`` (``int32[1]``) is this device's mesh index.

    Returns ``[n, rows / n, vp]``: ``[s, :, :vocab]`` is rank ``s``'s logits
    of this rank's row block, bit for bit what `lm_head_logits` then an
    all-to-all of ``[n, rows / n, vocab]`` deliver (the same dot, moved);
    ``vp`` (`a2a_padded_vocab`) pads the columns to whole weight tiles with 0.
    Each copy moves one block's rows of one tile, in the sublane tiling
    Mosaic gives a ``rows / n``-row buffer, so no padded rows cross the ICI."""
    rows, hidden = x.shape
    vocab = w.shape[0]
    rpr = rows // n
    if rpr * n != rows:
        raise ValueError(f"{rows} rows do not split over {n} ranks")
    bv = min(bv, pl.cdiv(vocab, 128) * 128)
    tiles = pl.cdiv(vocab, bv)

    def kernel(rank_ref, x_ref, w_ref, out_ref, stage, send_sem, own_sem, recv_sem):
        j = pl.program_id(0)
        me = rank_ref[0]
        slot = lax.rem(j, _A2A_SLOTS)

        def copies(t, s):
            cols = out_ref.at[me, :, pl.ds(pl.multiple_of(t * bv, bv), bv)]
            own = pltpu.make_async_copy(stage.at[s, me], cols, own_sem.at[s])
            sends = []
            # Rank me's i-th send goes to me + i: no two ranks' i-th sends
            # share a target.
            for step in range(1, n):
                d = lax.rem(me + step, n)
                sends.append(
                    pltpu.make_async_remote_copy(
                        stage.at[s, d],
                        cols,
                        send_sem.at[s],
                        recv_sem.at[me],
                        device_id=(d,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                )
            return own, sends

        def wait_sends(t, s):
            own, sends = copies(t, s)
            own.wait()
            for c in sends:
                c.wait_send()

        @pl.when(j == 0)
        def _():
            # Every peer is in the call, so its output may be written.
            barrier = pltpu.get_barrier_semaphore()
            for d in range(n):
                pl.semaphore_signal(
                    barrier, inc=1, device_id=(d,), device_id_type=pl.DeviceIdType.MESH
                )
            pl.semaphore_wait(barrier, n)

        @pl.when(j >= _A2A_SLOTS)
        def _():
            wait_sends(j - _A2A_SLOTS, slot)

        logits = _dot(x_ref[...], w_ref[...]).astype(stage.dtype)
        if vocab % bv:
            # The last tile's rows past the shard are unspecified weight reads.
            col = j * bv + lax.broadcasted_iota(jnp.int32, logits.shape, 1)
            logits = jnp.where(col < vocab, logits, jnp.zeros_like(logits))
        for d in range(n):
            stage[slot, d] = logits[d * rpr : (d + 1) * rpr]
        own, sends = copies(j, slot)
        own.start()
        for c in sends:
            c.start()

        @pl.when(j == tiles - 1)
        def _():
            for back in range(min(_A2A_SLOTS, tiles) - 1, -1, -1):
                t = j - back
                wait_sends(t, lax.rem(t, _A2A_SLOTS))
            # Each peer sends one [rows / n, bv] block per tile.
            for step in range(1, n):
                src = lax.rem(me + n - step, n)
                block = out_ref.at[src, :, pl.ds(0, bv)]

                def recv(i, carry, src=src, block=block):
                    pltpu.make_async_copy(block, block, recv_sem.at[src]).wait()
                    return carry

                lax.fori_loop(0, tiles, recv, 0)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(tiles,),
            in_specs=[
                pl.BlockSpec((rows, hidden), lambda j, *_: (0, 0)),
                pl.BlockSpec((bv, hidden), lambda j, *_: (j, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((_A2A_SLOTS, n, rpr, bv), x.dtype),
                pltpu.SemaphoreType.DMA((_A2A_SLOTS,)),
                pltpu.SemaphoreType.DMA((_A2A_SLOTS,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((n, rpr, tiles * bv), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_bytes(rows, hidden, bv, a2a_out_rows(rows))
            + VMEM_HEADROOM,
        ),
        name="lm_head_stream_a2a",
        interpret=interpret,
    )(rank, x, w)
