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
"""The SP o_proj's all-to-all and o_proj in one kernel
(TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS).

The all-to-all hands rank ``d`` row block ``d`` of every rank's heads; o_proj
then contracts those E head blocks. Here each rank copies its row blocks
straight into the peers' VMEM by remote DMA and multiplies every block that
has landed against its rows of the replicated weight while the rest are on
the wire: the contraction is split by head block, each block's partial
product accumulated in f32 with that block's own row scales. So o_proj and
the rescale onto one shared scale (`sp_o_proj._o_proj_e4m3_rotated`) run
under the transfer, and the weight is read once, as before.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
# Barrier group: each call signals every rank once and waits for all of them.
_COLLECTIVE_ID = 0
# Output columns per grid step.
_TN = 1024
# Rows per MXU pass of a block, the largest that divides the block: each
# pass streams its rows past every weight tile pushed into the MXU.
_TMS = (1024, 512, 256, 128)
# Output columns per MXU pass.
_TU = 1024
_VMEM_MARGIN = 4 << 20
MAX_VMEM_LIMIT = 48 << 20
# The order 8 ranks take their blocks in: own, then the chip-pair core's
# (rank ^ 1: slot 1 for an even rank, 7 for an odd one), then outwards.
_ORDER_8 = (0, 1, 7, 2, 6, 3, 5, 4)


def _row_tile(rows: int) -> int | None:
    return next((tm for tm in _TMS if rows % tm == 0), None)


def vmem_limit_bytes(rows: int, k: int, n: int, blocks: int) -> int:
    """Received blocks (e4m3), f32 accumulator, two scale columns, the
    double-buffered weight / output / scale tiles, and one partial product."""
    tm = _row_tile(rows) or _TMS[0]
    need = (
        blocks * rows * k
        + rows * n * 4
        + 2 * rows * 128 * 4
        + 2 * k * _TN
        + 2 * rows * _TN * 2
        + 2 * max(blocks, 8) * max(rows, 128) * 4
        + tm * _TU * 4
    )
    return need + _VMEM_MARGIN


def supported(rows: int, k: int, n: int, blocks: int) -> bool:
    """Whether `exchange_o_proj` tiles ``rows`` rows (of each of ``blocks``
    blocks) of width ``k`` into ``n`` output columns."""
    return (
        _row_tile(rows) is not None
        and k % 128 == 0
        and n % _TN == 0
        and vmem_limit_bytes(rows, k, n, blocks) <= MAX_VMEM_LIMIT
    )


def _kernel(
    order_ref,
    rank_ref,
    q_ref,
    r_ref,
    w_ref,
    s_ref,
    out_ref,
    recv,
    acc,
    col,
    top,
    send_sem,
    recv_sem,
    *,
    axis,
    window,
):
    """Grid (block step j, column tile c). Step j multiplies slot ``order[j]``
    of ``recv`` (the rows source ``(rank + slot) % E`` sent; slot 0 is this
    rank's own block) by weight block ``order[j]`` (the replicated weight's
    block of that source), once the block is shifted onto the rows' largest
    scale. The sends go out in the same order, ``window`` in flight, so every
    rank's step j waits for the block its peer sent j-th."""
    j, c = pl.program_id(0), pl.program_id(1)
    steps, tiles = pl.num_programs(0), pl.num_programs(1)
    blocks, rows, k = recv.shape
    tn = w_ref.shape[2]
    tm = _row_tile(rows)
    me = rank_ref[0]
    slot = order_ref[j]

    def send(i):
        # Rank me - order[i] receives this rank's block in its slot order[i].
        s = order_ref[i]
        dst = (me + blocks - s) % blocks
        return pltpu.make_async_remote_copy(
            q_ref.at[dst],
            recv.at[s],
            send_sem.at[s],
            recv_sem.at[s],
            device_id={axis: dst},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def landed(s):
        # Byte-counted: the block in slot s is in (local copy or a peer's send).
        return pltpu.make_async_copy(recv.at[s], recv.at[s], recv_sem.at[s])

    def column(x):
        # [1, rows] (rows on lanes) -> [rows, 128], each row's value on every lane.
        return jnp.transpose(jnp.broadcast_to(x, (128, rows)))

    @pl.when((j == 0) & (c == 0))
    def _():
        pltpu.make_async_copy(q_ref.at[me], recv.at[0], recv_sem.at[0]).start()
        barrier = pltpu.get_barrier_semaphore()
        for d in range(blocks):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={axis: jnp.int32(d)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        # Every rank is in the call: its recv slots are live.
        pl.semaphore_wait(barrier, blocks)
        for i in range(1, min(window, blocks - 1) + 1):
            send(i).start()
        top[...] = column(jnp.max(r_ref[...], axis=0, keepdims=True))

    @pl.when(c == 0)
    def _():
        for i in range(window + 1, blocks):
            pl.when(j + window == i)(lambda i=i: send(i).start())
        landed(slot).wait()
        # The block's rows onto their largest scale over the E blocks
        # (`sp_quant_rows.rescale_rotated`'s bits).
        src = (me + slot) % blocks
        col[...] = column(r_ref[pl.ds(src, 1), :]) / top[...]
        for t in range(rows // tm):
            rs = pl.ds(t * tm, tm)
            shift = col[rs, :]
            for lane in range(0, k, 128):
                lanes = pl.ds(lane, 128)
                x = recv[slot, rs, lanes].astype(jnp.float32)
                recv[slot, rs, lanes] = (x * shift).astype(FP8)

    def tile(rs, us):
        """Rows ``rs`` x columns ``us`` of this column tile: the slot's
        partial product into the accumulator, the output at the last step."""
        cols = pl.ds(pl.multiple_of(c * tn + us.start, _TU), _TU)

        def part():
            return jnp.dot(
                recv[slot, rs, :], w_ref[0, :, us], preferred_element_type=jnp.float32
            )

        @pl.when(j == 0)
        def _():
            acc[rs, cols] = part()

        @pl.when((j > 0) & (j < steps - 1))
        def _():
            acc[rs, cols] += part()

        @pl.when(j == steps - 1)
        def _():
            y = (acc[rs, cols] + part()) * top[rs, 0:1] * s_ref[:, us]
            out_ref[rs, us] = y.astype(out_ref.dtype)

    for t in range(rows // tm):
        for u in range(tn // _TU):
            tile(pl.ds(t * tm, tm), pl.ds(u * _TU, _TU))

    @pl.when((j == steps - 1) & (c == tiles - 1))
    def _():
        for i in range(1, blocks):
            send(i).wait_send()


@functools.partial(jax.jit, static_argnames=("axis", "order", "window", "interpret"))
def exchange_o_proj(
    q: jax.Array,
    r: jax.Array,
    rank: jax.Array,
    w: jax.Array,
    s: jax.Array,
    *,
    axis: str,
    order: tuple[int, ...] | None = None,
    window: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside a ``shard_map`` over `axis` (E ranks, mesh index = rank): this
    rank's (``rank``, int32) row block of o_proj over every rank's heads.
    ``q`` e4m3 ``[E, R, K]``: this rank's heads, block ``d`` the rows rank
    ``d`` owns; ``r`` f32 ``[E, R, 1]``: the power-of-two scales of this
    rank's rows, block ``e`` from rank ``e`` (the scales' all-to-all); ``w``
    e4m3 ``[E, K, N]``: the replicated weight, block ``j`` rank ``(rank + j)
    % E``'s heads; ``s`` ``[N]``: its column scale. Returns bf16 ``[R, N]``,
    ``sum_e (q_e @ w_e) * r_e * s``: `_o_proj_e4m3_rotated`'s math without
    the e4m3 rescale onto ``max_e r_e``. ``order``: the slots (0 first) in
    the order they are sent and multiplied; ``window``: sends in flight
    (default all)."""
    blocks, rows, k = q.shape
    n = w.shape[2]
    assert w.shape == (blocks, k, n), (q.shape, w.shape)
    assert supported(rows, k, n, blocks), (q.shape, w.shape)
    if order is None:
        order = _ORDER_8 if blocks == 8 else tuple(range(blocks))
    order = tuple(order)
    assert sorted(order) == list(range(blocks)) and order[0] == 0, order
    window = blocks - 1 if window is None else window
    tn = _TN
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(blocks, n // tn),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((blocks, rows), lambda j, c, o, rk: (0, 0)),
            pl.BlockSpec((1, k, tn), lambda j, c, o, rk: (o[j], 0, c)),
            pl.BlockSpec((1, tn), lambda j, c, o, rk: (0, c)),
        ],
        # Written at the last step only: the block index stays put until then.
        out_specs=pl.BlockSpec(
            (rows, tn), lambda j, c, o, rk: (0, jnp.where(j == blocks - 1, c, 0))
        ),
        scratch_shapes=[
            pltpu.VMEM((blocks, rows, k), FP8),
            pltpu.VMEM((rows, n), jnp.float32),
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((blocks,)),
            pltpu.SemaphoreType.DMA((blocks,)),
        ],
    )
    return pl.pallas_call(
        functools.partial(_kernel, axis=axis, window=window),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((rows, n), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            collective_id=_COLLECTIVE_ID,
            vmem_limit_bytes=vmem_limit_bytes(rows, k, n, blocks),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_sp_o_exchange",
    )(
        jnp.asarray(order, jnp.int32),
        jnp.reshape(rank, (1,)).astype(jnp.int32),
        q,
        r.reshape(blocks, rows),
        w,
        s.astype(jnp.float32).reshape(1, n),
    )
