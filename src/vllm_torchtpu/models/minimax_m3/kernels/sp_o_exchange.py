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

Given bf16 rows and their row scales (`q_scale`), the kernel also quantizes
the rows to e4m3 itself, block by block in the order they are sent, each
block's send starting once it is quantized, so the quantization runs under
the transfer instead of before it (and no e4m3 copy goes through HBM). It
can also send the row scales to their rows' owners itself, under the
quantization, in place of the scales' all-to-all before the kernel.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import sp_quant_rows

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
# With the in-kernel quantization (its 7 send blocks: ~55 MiB at 1024 rows
# a block, the served 8K-token SP step).
MAX_VMEM_LIMIT_QUANTIZE = 60 << 20
# Rows per staged bf16 chunk of the in-kernel quantization (two in flight),
# and per quantized row group (one scale column of vregs).
_QUANT_CHUNK = 256
_QUANT_GROUP = 128
# The order 8 ranks take their blocks in: own, then the chip-pair core's
# (rank ^ 1: slot 1 for an even rank, 7 for an odd one), then outwards.
_ORDER_8 = (0, 1, 7, 2, 6, 3, 5, 4)


def _row_tile(rows: int) -> int | None:
    return next((tm for tm in _TMS if rows % tm == 0), None)


def _quant_chunk(rows: int) -> int:
    # rows: a multiple of _QUANT_GROUP (`_row_tile`).
    return _QUANT_CHUNK if rows % _QUANT_CHUNK == 0 else _QUANT_GROUP


def vmem_limit_bytes(
    rows: int, k: int, n: int, blocks: int, quantize: bool = False
) -> int:
    """Received blocks (e4m3), f32 accumulator, two scale columns, the
    double-buffered weight / output / scale tiles, and one partial product;
    when the kernel quantizes, also the e4m3 send blocks, the staged bf16
    chunks, the rows' scales and (`scale_table`) their looked-up copy and
    the table."""
    tm = _row_tile(rows) or _TMS[0]
    quant = 0
    if quantize:
        quant = (
            (blocks - 1) * rows * k
            + 2 * _quant_chunk(rows) * k * 2
            + 3 * max(blocks, 8) * max(rows, 128) * 4
            + 2 * 8 * 128 * 4
        )
    need = quant + (
        blocks * rows * k
        + rows * n * 4
        + 2 * rows * 128 * 4
        + 2 * k * _TN
        + 2 * rows * _TN * 2
        + 2 * max(blocks, 8) * max(rows, 128) * 4
        + tm * _TU * 4
    )
    return need + _VMEM_MARGIN


def supported(rows: int, k: int, n: int, blocks: int, quantize: bool = False) -> bool:
    """Whether `exchange_o_proj` tiles ``rows`` rows (of each of ``blocks``
    blocks) of width ``k`` into ``n`` output columns (``quantize``: from
    bf16 rows)."""
    return (
        _row_tile(rows) is not None
        and k % 128 == 0
        and n % _TN == 0
        and vmem_limit_bytes(rows, k, n, blocks, quantize)
        <= (MAX_VMEM_LIMIT_QUANTIZE if quantize else MAX_VMEM_LIMIT)
    )


def _select(values: tuple[int, ...], i):
    """``values[i]`` for a static tuple and a scalar index: a select chain
    (no table operand to copy into SMEM)."""
    if isinstance(i, int):
        return jnp.int32(values[i])
    v = jnp.int32(values[-1])
    for x in range(len(values) - 2, -1, -1):
        v = jnp.where(i == x, jnp.int32(values[x]), v)
    return v


def _lookup(table: tuple[tuple[int, ...], ...], row, i):
    """``table[row][i]`` (`_order_table`) as code; one select chain over ``i``
    when every rank has the same order."""
    if len(set(table)) == 1:
        return _select(table[0], i)
    v = _select(table[-1], i)
    for r in range(len(table) - 2, -1, -1):
        v = jnp.where(row == r, _select(table[r], i), v)
    return v


def _kernel(
    rank_ref,
    *refs,
    axis,
    window,
    quantize,
    exchange_scales,
    lookup,
    order,
    send_order,
):
    """Grid (block step j, column tile c). Step j multiplies slot ``order[j]``
    of ``recv`` (the rows source ``(rank + slot) % E`` sent; slot 0 is this
    rank's own block) by weight block ``order[j]`` (the replicated weight's
    block of that source), once the block is shifted onto the rows' largest
    scale. The sends go out in ``send_order``, ``window`` in flight. Both
    orders are this rank's rows of the static ``[E][E]`` tables, compiled in
    (`_lookup`; the send order into ``send_tab`` at the first step).

    ``quantize``: ``q_ref`` holds bf16 rows and ``qs_ref`` their scales
    (lane-dense ``[E, R]``); before step 0 the E - 1 blocks to send are
    quantized into ``qbuf`` in send order, each send starting after its
    block, then this rank's own block straight into slot 0 of ``recv``.

    ``exchange_scales`` (with ``quantize``): no ``r`` operand; each rank
    copies row ``d`` of ``qs_ref`` into row ``rank`` of rank ``d``'s ``r_ref``
    scratch once every rank is in the call, while it quantizes its blocks
    (the scales' all-to-all, under the quantization).

    ``lookup`` (with ``quantize``): ``qs_ref`` holds the rows' amax and
    ``t_ref`` `sp_quant_rows.scale_table`; the scales are looked up into a
    scratch first."""
    scale_sems = ()
    refs = list(refs)
    send_tab = refs.pop()
    t_ref = refs.pop(2) if lookup else None
    qs_lookup = refs.pop() if lookup else None
    if quantize and exchange_scales:
        (q_ref, qs_ref, w_ref, s_ref, out_ref, recv, acc, col, top,
         send_sem, recv_sem, qbuf, stage, stage_sem, r_ref,
         *scale_sems) = refs  # fmt: skip
    elif quantize:
        (q_ref, qs_ref, r_ref, w_ref, s_ref, out_ref, recv, acc, col, top,
         send_sem, recv_sem, qbuf, stage, stage_sem) = refs  # fmt: skip
    else:
        (q_ref, r_ref, w_ref, s_ref, out_ref, recv, acc, col, top,
         send_sem, recv_sem) = refs  # fmt: skip
    if lookup:
        amax_ref, qs_ref = qs_ref, qs_lookup
    j, c = pl.program_id(0), pl.program_id(1)
    steps, tiles = pl.num_programs(0), pl.num_programs(1)
    blocks, rows, k = recv.shape
    tn = w_ref.shape[2]
    tm = _row_tile(rows)
    me = rank_ref[0]
    slot = _lookup(order, me, j)

    def send(i):
        # Rank me - s receives this rank's i-th sent block in its slot s.
        s = send_tab[i]
        dst = (me + blocks - s) % blocks
        return pltpu.make_async_remote_copy(
            qbuf.at[s - 1] if quantize else q_ref.at[dst],
            recv.at[s],
            send_sem.at[s],
            recv_sem.at[s],
            device_id={axis: dst},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def landed(s):
        # Byte-counted: the block in slot s is in (local copy or a peer's send).
        return pltpu.make_async_copy(recv.at[s], recv.at[s], recv_sem.at[s])

    def send_scales(o):
        # This rank's scales of rank me + o's rows into that rank's row me.
        dst = (me + o) % blocks
        scale_send_sem, scale_recv_sem = scale_sems
        return pltpu.make_async_remote_copy(
            qs_ref.at[pl.ds(dst, 1)],
            r_ref.at[pl.ds(me, 1)],
            scale_send_sem.at[o],
            scale_recv_sem.at[me],
            device_id={axis: dst},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def scales_landed(e):
        # Byte-counted: rank e's scales of this rank's rows are in row e.
        row = r_ref.at[pl.ds(e, 1)]
        return pltpu.make_async_copy(row, row, scale_sems[1].at[e])

    def column(x):
        # [1, n] (rows on lanes) -> [n, 128], each row's value on every lane.
        return jnp.transpose(jnp.broadcast_to(x, (128, x.shape[1])))

    def signal_all():
        barrier = pltpu.get_barrier_semaphore()
        for d in range(blocks):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={axis: jnp.int32(d)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        return barrier

    def quantize_blocks():
        # Chunk n of the staged sequence: block position p = n // per (the
        # sends in order, this rank's own block last), its rows chunk n % per.
        ch = stage.shape[1]
        per = rows // ch
        total = blocks * per

        def chunk(n):
            p, part = n // per, n % per
            s = send_tab[(p + 1) % blocks]
            src = (me + blocks - s) % blocks
            return s, src, pl.multiple_of(part * ch, ch)

        def copy(n):
            # Chunk n (past the last: chunk 0 again) into stage buffer n % 2.
            _, src, r0 = chunk(n % total)
            b = n % 2
            return pltpu.make_async_copy(
                q_ref.at[src, pl.ds(r0, ch)], stage.at[b], stage_sem.at[b]
            )

        def quant(n, dst):
            # The rows' e4m3 bits as `sp_quant_rows`' "2k" pass gives them.
            _, src, r0 = chunk(n)
            b = n % 2
            for g in range(0, ch, _QUANT_GROUP):
                out_rows = pl.ds(pl.multiple_of(r0 + g, _QUANT_GROUP), _QUANT_GROUP)
                # Row src of the scales' lane group (a dynamic sublane and lane
                # offset do not load together): the others masked to 0.
                group = qs_ref[:, out_rows]
                mine = jax.lax.broadcasted_iota(jnp.int32, group.shape, 0) == src
                scale = column(
                    jnp.sum(jnp.where(mine, group, 0.0), axis=0, keepdims=True)
                )
                rs = pl.ds(g, _QUANT_GROUP)
                for lane in range(0, k, 128):
                    lanes = pl.ds(lane, 128)
                    x = stage[b, rs, lanes].astype(jnp.float32)
                    dst[out_rows, lanes] = (x / scale).astype(FP8)

        def block(p, dst):
            # The chunks of block position p; the next chunk is always in
            # flight (past the last, a dummy re-read drained at the end: a
            # DMA start under pl.when in a loop costs every iteration).
            def body(part, carry):
                n = p * per + part
                copy(n + 1).start()
                copy(n).wait()
                quant(n, dst(n))
                return carry

            jax.lax.fori_loop(0, per, body, 0)

        def send_block(n):
            s, _, _ = chunk(n)
            return qbuf.at[s - 1]

        barrier = signal_all()
        copy(0).start()
        sends = min(window, blocks - 1)
        block(0, send_block)
        # Every rank is in the call: its recv slots are live.
        pl.semaphore_wait(barrier, blocks)
        if exchange_scales:
            for o in range(blocks):
                send_scales(o).start()
        send(1).start()

        def send_body(p, carry):
            block(p, send_block)
            send(p + 1).start()
            return carry

        def held_body(p, carry):
            # Sent from a later step (`window`).
            block(p, send_block)
            return carry

        jax.lax.fori_loop(1, sends, send_body, 0)
        jax.lax.fori_loop(sends, blocks - 1, held_body, 0)
        block(blocks - 1, lambda n: recv.at[0])
        copy(total).wait()

    @pl.when((j == 0) & (c == 0))
    def _():
        # This rank's send order, read by every send from here on.
        for i in range(blocks):
            send_tab[i] = _select(tuple(row[i] for row in send_order), me)
        if lookup:
            for lane in range(0, rows, 128):
                lanes = pl.ds(lane, 128)
                qs_ref[:, lanes] = sp_quant_rows.lookup_scales(
                    amax_ref[:, lanes], t_ref[...]
                )
        if quantize:
            quantize_blocks()
            if exchange_scales:
                for e in range(blocks):
                    scales_landed(e).wait()
        else:
            pltpu.make_async_copy(q_ref.at[me], recv.at[0], recv_sem.at[0]).start()
            barrier = signal_all()
            # Every rank is in the call: its recv slots are live.
            pl.semaphore_wait(barrier, blocks)
            for i in range(1, min(window, blocks - 1) + 1):
                send(i).start()
        top[...] = column(jnp.max(r_ref[...], axis=0, keepdims=True))

    @pl.when(c == 0)
    def _():
        for i in range(window + 1, blocks):
            pl.when(j + window == i)(lambda i=i: send(i).start())
        if quantize:
            # This rank's own block was quantized into slot 0 above.
            pl.when(j > 0)(lambda: landed(slot).wait())
        else:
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
        if exchange_scales:
            for o in range(blocks):
                send_scales(o).wait_send()


def link_send_order(
    layout, order: tuple[int, ...] = _ORDER_8
) -> tuple[tuple[int, ...], ...]:
    """Per-rank send order (`exchange_o_proj`'s ``send_order``) for 8 ranks on
    4 chips x 2 cores in a 2x2 grid. ``layout``: per mesh index, ``(chip
    coords, core on chip)``. Each rank sends first to the chip one step along
    grid dim 1, then along dim 0, then to the diagonal chip, and to its
    chip-pair core last; within a class, in the order the receivers multiply
    the blocks (``order``). On tpu7x 2x2x1 the blocks a rank sent across dim 1
    after its dim-0 and diagonal ones were overtaken by diagonal traffic
    routed through that link and landed last, at a step that waits for them."""
    coords = [tuple(int(x) for x in c) for c, _ in layout]
    cores = [int(k) for _, k in layout]
    chips = sorted(set(coords))
    if len(layout) != 8 or sorted(zip(coords, cores)) != [
        (c, k) for c in chips for k in (0, 1)
    ]:
        raise ValueError(f"not 4 chips x 2 cores: {layout}")
    dims = [d for d in range(len(chips[0])) if len({c[d] for c in chips}) > 1]
    if len(dims) != 2:
        raise ValueError(f"chips not in a 2x2 grid: {chips}")
    step = {s: i for i, s in enumerate(order)}

    def link(a, b):
        diff = [d for d in dims if coords[a][d] != coords[b][d]]
        if not diff:
            return 3  # chip-pair core
        return 2 if len(diff) == 2 else (0 if diff[0] == dims[1] else 1)

    return tuple(
        (0,) + tuple(sorted(range(1, 8), key=lambda s: (link(r, (r - s) % 8), step[s])))
        for r in range(8)
    )


def _order_table(order, blocks: int) -> tuple[tuple[int, ...], ...]:
    # One order for every rank, or one per rank (mesh index).
    if order and not isinstance(order[0], int):
        table = tuple(tuple(int(x) for x in row) for row in order)
    else:
        table = (tuple(int(x) for x in order),) * blocks
    assert len(table) == blocks, table
    for row in table:
        assert sorted(row) == list(range(blocks)) and row[0] == 0, row
    return table


@functools.partial(
    jax.jit, static_argnames=("axis", "order", "send_order", "window", "interpret")
)
def exchange_o_proj(
    q: jax.Array,
    r: jax.Array | None,
    rank: jax.Array,
    w: jax.Array,
    s: jax.Array,
    *,
    axis: str,
    q_scale: jax.Array | None = None,
    order: tuple[int, ...] | tuple[tuple[int, ...], ...] | None = None,
    send_order: tuple[int, ...] | tuple[tuple[int, ...], ...] | None = None,
    window: int | None = None,
    scale_table: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside a ``shard_map`` over `axis` (E ranks, mesh index = rank): this
    rank's (``rank``, int32) row block of o_proj over every rank's heads.
    ``q`` e4m3 ``[E, R, K]``: this rank's heads, block ``d`` the rows rank
    ``d`` owns; ``r`` f32 ``[E, R, 1]``: the power-of-two scales of this
    rank's rows, block ``e`` from rank ``e`` (the scales' all-to-all), or
    None with ``q_scale``: the kernel exchanges ``q_scale`` itself; ``w``
    e4m3 ``[E, K, N]``: the replicated weight, block ``j`` rank ``(rank + j)
    % E``'s heads; ``s`` ``[N]``: its column scale. Returns bf16 ``[R, N]``,
    ``sum_e (q_e @ w_e) * r_e * s``: `_o_proj_e4m3_rotated`'s math without
    the e4m3 rescale onto ``max_e r_e``. ``q_scale`` f32 ``[E, R, 1]``: ``q``
    is bf16 and the kernel sends ``e4m3(q / q_scale)`` (the bits of
    `sp_quant_rows.quantize_rows_pow2`'s "2k" mode). ``scale_table``
    (`sp_quant_rows.scale_table`, with ``q_scale``): ``q_scale`` is the
    rows' amax (bf16 values, ``E * R`` of them, lane-dense) and the kernel
    looks their scales up. ``order``: the slots (0 first) in the order they
    are multiplied, one tuple for every rank or one per rank; ``send_order``:
    the slots in the order this rank sends its blocks to their owners (rank
    ``rank - slot`` takes slot ``slot``), likewise (default ``order``);
    ``window``: sends in flight (default all)."""
    blocks, rows, k = q.shape
    n = w.shape[2]
    quantize = q_scale is not None
    lookup = scale_table is not None
    assert quantize or not lookup, "amax to look scales up for: q_scale"
    exchange_scales = r is None
    assert quantize or not exchange_scales, "scales to exchange: q_scale"
    assert w.shape == (blocks, k, n), (q.shape, w.shape)
    assert q.dtype == (jnp.bfloat16 if quantize else FP8), q.dtype
    assert supported(rows, k, n, blocks, quantize), (q.shape, w.shape)
    if order is None:
        order = _ORDER_8 if blocks == 8 else tuple(range(blocks))
    order = _order_table(order, blocks)
    send_order = order if send_order is None else _order_table(send_order, blocks)
    window = blocks - 1 if window is None else window
    assert 1 <= window <= blocks - 1, window
    # A held send starts at its sender's step, which only waits on blocks
    # sent in the same order.
    assert window == blocks - 1 or send_order == order, (window, send_order)
    tn = _TN
    lane_dense = pl.BlockSpec((blocks, rows), lambda j, c, rk: (0, 0))
    in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
    operands = [q]
    if quantize:
        in_specs.append(lane_dense)
        operands.append(q_scale.reshape(blocks, rows))
    if lookup:
        table_shape = sp_quant_rows.SCALE_TABLE_SHAPE
        assert scale_table.shape == table_shape and rows % 128 == 0, rows
        in_specs.append(pl.BlockSpec(table_shape, lambda j, c, rk: (0, 0)))
        operands.append(scale_table)
    if not exchange_scales:
        in_specs.append(lane_dense)
        operands.append(r.reshape(blocks, rows))
    in_specs += [
        pl.BlockSpec((1, k, tn), lambda j, c, rk: (_lookup(order, rk[0], j), 0, c)),
        pl.BlockSpec((1, tn), lambda j, c, rk: (0, c)),
    ]
    operands += [w, s.astype(jnp.float32).reshape(1, n)]
    scratch = [
        pltpu.VMEM((blocks, rows, k), FP8),
        pltpu.VMEM((rows, n), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.SemaphoreType.DMA((blocks,)),
        pltpu.SemaphoreType.DMA((blocks,)),
    ]
    if quantize:
        scratch += [
            pltpu.VMEM((blocks - 1, rows, k), FP8),
            pltpu.VMEM((2, _quant_chunk(rows), k), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
        ]
    if exchange_scales:
        scratch += [
            pltpu.VMEM((blocks, rows), jnp.float32),
            pltpu.SemaphoreType.DMA((blocks,)),
            pltpu.SemaphoreType.DMA((blocks,)),
        ]
    if lookup:
        scratch.append(pltpu.VMEM((blocks, rows), jnp.float32))
    scratch.append(pltpu.SMEM((blocks,), jnp.int32))  # this rank's send order
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(blocks, n // tn),
        in_specs=in_specs,
        # Written at the last step only: the block index stays put until then.
        out_specs=pl.BlockSpec(
            (rows, tn), lambda j, c, rk: (0, jnp.where(j == blocks - 1, c, 0))
        ),
        scratch_shapes=scratch,
    )
    return pl.pallas_call(
        functools.partial(
            _kernel,
            axis=axis,
            window=window,
            quantize=quantize,
            exchange_scales=exchange_scales,
            lookup=lookup,
            order=order,
            send_order=send_order,
        ),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((rows, n), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            collective_id=_COLLECTIVE_ID,
            vmem_limit_bytes=vmem_limit_bytes(rows, k, n, blocks, quantize),
            # Every DMA is waited before the kernel ends and every slot, rank
            # and row offset comes from the validated order tables or rank
            # arithmetic: no Mosaic bounds or exit-semaphore checks.
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_sp_o_exchange",
    )(
        jnp.reshape(rank, (1,)).astype(jnp.int32),
        *operands,
    )
