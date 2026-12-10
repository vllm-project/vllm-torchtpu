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
"""LM head on an e4m3 weight with one f32 scale per vocabulary row.

``logits = (x @ w.T) * scale``: the bf16 rows ``x`` meet the e4m3 weight
tiles straight on the MXU (a mixed bf16 x e4m3 matmul, no widening pass), so
a decode step reads half the bf16 head's bytes. The weight keeps vLLM's
``[vocab, hidden]`` layout and is contracted transposed.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# Vocabulary rows per weight tile (multiple of 128): 11 MiB of e4m3 at a
# 6144 hidden size, double-buffered.
BLOCK_V = 1792
# Activation rows per step; more rows split into row tiles.
BLOCK_M = 512


def _kernel(x_ref, w_ref, s_ref, o_ref):
    acc = jax.lax.dot_general(
        x_ref[...],
        w_ref[...],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    o_ref[...] = (acc * s_ref[...]).astype(o_ref.dtype)


def fp8_lm_head(
    x: jax.Array, weight: jax.Array, scale: jax.Array, interpret: bool = False
) -> jax.Array:
    """bf16 ``[rows, vocab]`` logits of bf16 ``x [rows, hidden]`` against the
    e4m3 ``weight [vocab, hidden]`` and its f32 per-row ``scale [1, vocab]``."""
    rows, hidden = x.shape
    vocab = weight.shape[0]
    bv = min(BLOCK_V, vocab)
    bm = min(BLOCK_M, rows)
    vmem = 2 * (bm * hidden * 2 + bv * hidden + bv * 4 + bm * bv * 2) + bm * bv * 4
    return pl.pallas_call(
        _kernel,
        # Row tiles innermost: a weight tile is fetched once for all of them.
        grid=(pl.cdiv(vocab, bv), pl.cdiv(rows, bm)),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda j, i: (i, 0)),
            pl.BlockSpec((bv, hidden), lambda j, i: (j, 0)),
            pl.BlockSpec((1, bv), lambda j, i: (0, j)),
        ],
        out_specs=pl.BlockSpec((bm, bv), lambda j, i: (i, j)),
        out_shape=jax.ShapeDtypeStruct((rows, vocab), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem + (8 << 20),
        ),
        name="fp8_lm_head",
        interpret=interpret,
    )(x, weight, scale)


# Barrier slot of `fp8_lm_head_all_to_all`, as the TP all-reduce's.
A2A_COLLECTIVE_ID = 0


def fp8_lm_head_all_to_all(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    n: int,
    interpret: bool = False,
) -> jax.Array:
    """Inside a ``shard_map`` over `axis` (`n` ranks): `fp8_lm_head` of ``x
    [n * k, hidden]`` (rows ``[d * k, (d + 1) * k)`` meant for rank ``d``)
    on this rank's vocab shard, each row block sent to its rank as the
    vocab tiles come off the MXU. Returns ``[n, k, v_pad]``: ``[s]`` is rank
    ``s``'s logits of this rank's row block, columns past the shard's vocab
    (``v_pad`` rounds it up to whole tiles) undefined. ``rank`` is this
    rank's mesh index (``int32[1]``).

    The same values as `fp8_lm_head` then an all-to-all of ``[n, k, vocab]``
    (each logit is the same dot of one row and one weight row); the copies
    of tile ``j`` overlap the weight stream of the tiles after it."""
    rows, hidden = x.shape
    vocab = weight.shape[0]
    k = rows // n
    if k * n != rows or k % 16:
        raise ValueError(f"{rows} rows: need {n} blocks of a multiple of 16")
    bv = min(BLOCK_V, pl.cdiv(vocab, 128) * 128)
    tiles = pl.cdiv(vocab, bv)

    def kernel(
        rank_ref, x_ref, w_ref, s_ref, out_ref, buf, send_sem, recv_sem, own_sem
    ):
        j = pl.program_id(0)
        me = rank_ref[0]
        slot = j % 2

        def copies(t, s):
            cols = pl.ds(pl.multiple_of(t * bv, bv), bv)
            local = pltpu.make_async_copy(
                buf.at[s, me], out_ref.at[me, :, cols], own_sem.at[s]
            )
            remote = [
                pltpu.make_async_remote_copy(
                    buf.at[s, d],
                    out_ref.at[me, :, cols],
                    send_sem.at[s],
                    recv_sem,
                    device_id={axis: d},
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for d in range(n)
            ]
            return local, remote

        def start(t, s):
            local, remote = copies(t, s)
            local.start()
            for d, c in enumerate(remote):
                pl.when(d != me)(c.start)

        def wait_sends(t, s):
            local, remote = copies(t, s)
            local.wait()
            for d, c in enumerate(remote):
                pl.when(d != me)(c.wait_send)

        @pl.when(j == 0)
        def _():
            # Every rank has entered the call: its output buffer is live.
            barrier = pltpu.get_barrier_semaphore()
            for d in range(n):
                pl.semaphore_signal(
                    barrier,
                    inc=1,
                    device_id={axis: d},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, n)

        # A buffer slot is reused two tiles on: its copies are done by then.
        @pl.when(j >= 2)
        def _():
            wait_sends(j - 2, slot)

        acc = jax.lax.dot_general(
            x_ref[...],
            w_ref[...],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        buf[slot] = (acc * s_ref[...]).astype(buf.dtype).reshape(n, k, bv)
        start(j, slot)

        @pl.when(j == tiles - 1)
        def _():
            if tiles > 1:
                wait_sends(j - 1, 1 - slot)
            wait_sends(j, slot)
            # (n - 1) peers' copies of every tile, all the same size.
            tile = out_ref.at[me, :, pl.ds(0, bv)]

            def recv(i, carry):
                pltpu.make_async_copy(tile, tile, recv_sem).wait()
                return carry

            jax.lax.fori_loop(0, (n - 1) * tiles, recv, 0)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(tiles,),
            in_specs=[
                pl.BlockSpec((rows, hidden), lambda j, *_: (0, 0)),
                pl.BlockSpec((bv, hidden), lambda j, *_: (j, 0)),
                pl.BlockSpec((1, bv), lambda j, *_: (0, j)),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, n, k, bv), x.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((n, k, tiles * bv), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=A2A_COLLECTIVE_ID,
            vmem_limit_bytes=2 * (rows * hidden * 2 + bv * hidden + bv * 4)
            + 2 * rows * bv * 2
            + rows * bv * 4
            + (8 << 20),
        ),
        name="fp8_lm_head_all_to_all",
        interpret=interpret,
    )(rank, x, weight, scale)
