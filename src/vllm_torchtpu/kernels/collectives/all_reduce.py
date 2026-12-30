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
"""All-reduce of a small `[T, D]` tensor over one mesh axis in one Pallas
kernel.

Decode all-reduces are latency bound (timings on a v6e-8). Inside `shard_map`
over a one-axis mesh of `n` devices, the kernel first waits until every
device has entered it (so their buffers exist), then either

- one-shot: copies its whole tensor into every other device's receive
  buffer and sums the `n` tensors; or
- two-shot: splits the tensor into `n` tile-aligned blocks (column slices
  where the width allows, else a grid of row and column blocks), sends block
  `p` to device `p` (reduce-scatter), sums the block it owns and copies the
  sum into every device's output (all-gather), sending `(n - 1) / n` of the
  tensor twice.

Every device sums the `n` contributions in f32 in device order, so all get
the same result.

Larger all-reduces are bandwidth bound (timings on a v6e-8), and the
two-shot's sends to every device cross several links each.
`all_reduce_ring_shard` instead passes the tensor around a ring of the
devices given in link order (each hop one link), half of it each way. The
tensor is cut into `2n` blocks, one per ring
position and direction: in the reduce-scatter each block's running sum moves
one hop and gains that device's part per step, so after `n - 1` steps every
device holds two reduced blocks, which the all-gather then forwards around
the ring into every device's output. Each block moves in up to 8 pieces, each
forwarded as soon as it arrives and is summed, so the hops overlap. The
running sums travel as the input dtype (bf16), rounded at each hop (XLA's
ring all-reduce rounded them the same way in runs on a v6e-8); the all-gather
copies one device's result to all, so all get the same result. The buffers
take 2.75 times the tensor in
VMEM. A tensor over the VMEM budget is reduced in row chunks, one ring pass
each: it stays in HBM, the first hop of a pass sends from there, and the
pieces a device adds are loaded into VMEM in the order the steps use them,
so the loads overlap the hops.

`reduce_scatter_ring_shard` and `all_gather_ring_shard` run the ring's two
phases as separate kernels over blocks of whole rows (`ring_rows_layout`):
after the reduce-scatter each device holds the summed rows of its two
blocks (`ring_row_blocks`), and the all-gather puts every device's rows back
into a whole tensor on all of them. Between the two, a model can work on
its own rows alone (sequence parallelism).

`produce_all_reduce_shard` runs the two-shot in the kernel that computes
its input, for example `matmul_all_reduce_shard`'s `x @ w.T + addend` (a
latent MoE's up projection plus its shared expert). The barrier is about a
third of a decode all-reduce (measured: 3.3 of 10.8 us for a `[16, 3072]`
bf16 tensor on a v6e-8); each device signals it before the computation and
waits after, so its round trip overlaps the computation, and the result goes
to the other devices straight from VMEM.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import util
from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

# A tile's lanes: `num_lanes` of every chip in `pltpu.get_tpu_info`.
_LANES = 128
# bf16 rows of one (16, 128) tile: a two-shot block starts on one.
_ROW_TILE = 16
# Pieces per ring block. 8 needs 2 * 2 * 7 * 8 receive and 2 * 7 * 8 load
# semaphores at 8 devices, a count the kernel compiled with on a v6e-8.
_MAX_RING_PIECES = 8
# Row chunks `ring_chunks` tries at most. The kernel unrolls one ring pass per
# chunk, so this bounds its size.
_MAX_RING_CHUNKS = 16
_HBM = pl.BlockSpec(memory_space=pltpu.HBM)
_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]
_MESH = pl.DeviceIdType.MESH


def _vmem_limit(interpret: bool) -> int | None:
    """Half the chip's VMEM, for the receive buffers; None (the compiler's
    default) under the interpreter, which has no chip to ask."""
    if interpret:
        return None
    return pltpu.get_tpu_info().vmem_capacity_bytes // 2


def chip_vmem_bytes() -> int:
    """The chip's VMEM bytes. A host with no TPU (the interpreter, a CPU
    test) plans with a v6e's."""
    if pltpu.is_tpu_device():
        info = pltpu.get_tpu_info()
    else:
        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
    return info.vmem_capacity_bytes


def ring_vmem_budget() -> int:
    """VMEM for the ring's buffers (2.75 times the rows reduced at once): 3/8
    of the chip's (`chip_vmem_bytes`), which is 3/4 of the kernels' limit
    (`_vmem_limit`) and 48 MiB on a v6e."""
    return chip_vmem_bytes() * 3 // 8


def _cost_estimate(x: jax.Array, n: int, *, oneshot: bool) -> pl.CostEstimate:
    """A one-shot device sums all `n` copies of `x`, reads `x` for itself
    and for each of the `n - 1` devices it sends it to. A two-shot or ring
    device sums its `1 / n` of them, and sends `(n - 1) / n` of `x` to
    scatter and as much to gather."""
    if oneshot:
        summed, reads, sends = x.size, n, n - 1
    else:
        summed, reads, sends = x.size / n, 1, 2 * (n - 1) / n
    return estimate(
        flops=(n - 1) * summed,
        bytes_accessed=(reads + 1) * nbytes(x),  # and the output
        remote_bytes_transferred=sends * nbytes(x),
    )


def _wait(ref, sem) -> None:
    """Wait until `sem` has counted one copy of `ref`'s bytes."""
    pltpu.make_async_copy(ref, ref, sem).wait()


def two_shot_split(rows: int, cols: int, n: int) -> tuple[int, int] | None:
    """The (row blocks, column blocks) grid of `n` tile-aligned two-shot
    blocks of a `[rows, cols]` tensor, with as many column blocks as fit;
    None if no grid does."""
    col_splits = n
    while col_splits >= 1:
        row_splits = n // col_splits
        if (
            n % col_splits == 0
            and cols % (col_splits * _LANES) == 0
            and rows % (row_splits * _ROW_TILE) == 0
        ):
            return row_splits, col_splits
        col_splits //= 2
    return None


def _signal_barrier(me: jax.Array, n: int) -> jax.Array:
    """Tells every other device that this one has entered the kernel and
    returns the barrier semaphore their signals count on."""
    barrier = pltpu.get_barrier_semaphore()
    for k in range(1, n):
        pl.semaphore_signal(
            barrier, 1, device_id=(lax.rem(me + k, n),), device_id_type=_MESH
        )
    return barrier


def _exchange(
    src,
    o_hbm,
    buf,
    acc_out,
    local_sem,
    send_sem,
    recv_sem,
    *,
    barrier,
    me,
    n,
    oneshot,
    split,
):
    """The all-reduce of `src` (in HBM or VMEM) into `o_hbm`, once this
    device has signalled `barrier` (`_signal_barrier`)."""
    rows, cols = src.shape
    row_splits, col_splits = split
    height, width = rows // row_splits, cols // col_splits

    def part(ref, p):
        """Device `p`'s block of `ref` (all of it in one-shot)."""
        if oneshot:
            return ref
        first_row = pl.multiple_of((p // col_splits) * height, _ROW_TILE)
        first_col = pl.multiple_of(lax.rem(p, col_splits) * width, _LANES)
        return ref.at[pl.ds(first_row, height), pl.ds(first_col, width)]

    def send(src, dst, phase, peer):
        pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=send_sem.at[phase],
            recv_sem=recv_sem.at[phase],
            device_id=(peer,),
            device_id_type=_MESH,
        ).start()

    # Own contribution, while the barrier waits.
    own = pltpu.make_async_copy(part(src, me), buf.at[me], local_sem)
    own.start()
    pl.semaphore_wait(barrier, n - 1)

    # Device p's contribution (its slice `me` in two-shot) lands in buf[p].
    for k in range(1, n):
        peer = lax.rem(me + k, n)
        send(part(src, peer), buf.at[me], 0, peer)
    own.wait()
    for _ in range(n - 1):
        _wait(buf.at[0], recv_sem.at[0])

    total = buf[0].astype(jnp.float32)
    for p in range(1, n):
        total += buf[p].astype(jnp.float32)
    acc_out[...] = total.astype(acc_out.dtype)

    out = pltpu.make_async_copy(acc_out, part(o_hbm, me), local_sem)
    out.start()
    if not oneshot:
        for k in range(1, n):
            send(acc_out, part(o_hbm, me), 1, lax.rem(me + k, n))
        for _ in range(n - 1):
            _wait(acc_out, recv_sem.at[1])
            _wait(acc_out, send_sem.at[1])
    for _ in range(n - 1):
        _wait(buf.at[0], send_sem.at[0])
    out.wait()


def _kernel(x_hbm, o_hbm, *scratch, axis_name, n, oneshot, split):
    # The device index from Mosaic: with the pinned `libtpu` on a v6e-8, XLA
    # didn't partition a program with a `partition-id` outside the kernel
    # (observed), and an index operand would be a per-rank input.
    me = lax.axis_index(axis_name)
    barrier = _signal_barrier(me, n)
    _exchange(
        x_hbm,
        o_hbm,
        *scratch,
        barrier=barrier,
        me=me,
        n=n,
        oneshot=oneshot,
        split=split,
    )


def all_reduce_shard(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    oneshot: bool,
    collective_id: int,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: `x` `[T, D]` summed over the `num_devices` of the
    mesh axis `axis_name`.

    Two-shot needs a `two_shot_split` of `x`. `collective_id` picks the
    barrier semaphore: kernels that can run in one program need distinct ids.
    """
    rows, cols = x.shape
    n = num_devices
    split = (1, 1) if oneshot else two_shot_split(rows, cols, n)
    if split is None:
        raise ValueError(f"two-shot all-reduce cannot split {x.shape} {n} ways")
    height, width = rows // split[0], cols // split[1]
    return pl.pallas_call(
        functools.partial(
            _kernel, axis_name=axis_name, n=n, oneshot=oneshot, split=split
        ),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        cost_estimate=_cost_estimate(x, n, oneshot=oneshot),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[_HBM],
            out_specs=_HBM,
            scratch_shapes=[
                pltpu.VMEM((n, height, width), x.dtype),
                pltpu.VMEM((height, width), x.dtype),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_limit(interpret),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"all_reduce_{'one' if oneshot else 'two'}shot",
    )(x)


def _produce_kernel(*refs, produce, operands, scratch, axis_name, n, split):
    o_hbm, out = refs[operands : operands + 2]
    me = lax.axis_index(axis_name)
    barrier = _signal_barrier(me, n)
    produce(*refs[:operands], out, *refs[operands + 2 : operands + 2 + scratch])
    _exchange(
        out,
        o_hbm,
        *refs[operands + 2 + scratch :],
        barrier=barrier,
        me=me,
        n=n,
        oneshot=False,
        split=split,
    )


def produce_all_reduce_shard(
    produce: Callable[..., None],
    operands: Sequence[jax.Array],
    out: jax.ShapeDtypeStruct,
    *,
    axis_name: str,
    num_devices: int,
    collective_id: int,
    cost_estimate: pl.CostEstimate,
    name: str,
    scratch_shapes: Sequence[Any] = (),
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: the `[T, D]` tensor `out` that
    `produce(*operand_refs, out_ref, *scratch_refs)` writes into VMEM, summed
    over the `num_devices` of the mesh axis `axis_name` by the two-shot, in
    one kernel and one grid step.

    Each device signals the barrier before `produce` runs and waits after,
    so the barrier's round trip overlaps it, and `out` goes to the other
    devices straight from VMEM. The operands are whole VMEM operands: in
    xprof traces on a v6e, XLA prefetched such operands while earlier ops
    ran. `cost_estimate` counts `produce` with its operands; the two-shot's
    sum, sends and HBM output are added. Needs a `two_shot_split` of `out`;
    `collective_id` as in `all_reduce_shard`.
    """
    n = num_devices
    rows, cols = out.shape
    split = two_shot_split(rows, cols, n)
    if split is None:
        raise ValueError(f"two-shot all-reduce cannot split {out.shape} {n} ways")
    height, width = rows // split[0], cols // split[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    reduced = _cost_estimate(out, n, oneshot=False)
    limit = None if interpret else vmem_limit_bytes
    return pl.pallas_call(
        functools.partial(
            _produce_kernel,
            produce=produce,
            operands=len(operands),
            scratch=len(scratch_shapes),
            axis_name=axis_name,
            n=n,
            split=split,
        ),
        out_shape=out,
        cost_estimate=estimate(
            flops=cost_estimate.flops + reduced.flops,
            transcendentals=cost_estimate.transcendentals,
            bytes_accessed=cost_estimate.bytes_accessed + nbytes(out),
            remote_bytes_transferred=reduced.remote_bytes_transferred,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[vmem] * len(operands),
            out_specs=_HBM,
            scratch_shapes=[
                pltpu.VMEM(out.shape, out.dtype),
                *scratch_shapes,
                pltpu.VMEM((n, height, width), out.dtype),
                pltpu.VMEM((height, width), out.dtype),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_limit(interpret) if limit is None else limit,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=name,
    )(*operands)


def _matmul(x_ref, w_ref, addend_ref, out_ref):
    # Rounded as `kernels/dense_matmul.py` rounds a product with an addend:
    # the bf16 product, then the bf16 sum of it and the addend.
    product = lax.dot_general(
        x_ref[...], w_ref[...], _NT, preferred_element_type=jnp.float32
    ).astype(out_ref.dtype)
    out_ref[...] = (
        product.astype(jnp.float32) + addend_ref[...].astype(jnp.float32)
    ).astype(out_ref.dtype)


def matmul_all_reduce_shard(
    x: jax.Array,
    w: jax.Array,
    addend: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    collective_id: int,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: `x @ w.T + addend` (`x` `[T, K]`, `w` `[D, K]` in
    vLLM's `[out, in]` layout, `addend` `[T, D]`, all bf16) summed over the
    `num_devices` of the mesh axis `axis_name` by the two-shot, in one
    kernel (`produce_all_reduce_shard`).
    """
    rows, cols = addend.shape
    assert x.shape[0] == rows and w.shape == (cols, x.shape[1]), (
        x.shape,
        w.shape,
        addend.shape,
    )
    return produce_all_reduce_shard(
        _matmul,
        (x, w, addend),
        jax.ShapeDtypeStruct(addend.shape, addend.dtype),
        axis_name=axis_name,
        num_devices=num_devices,
        collective_id=collective_id,
        cost_estimate=estimate(
            flops=2 * rows * x.shape[1] * cols + rows * cols,
            bytes_accessed=nbytes(x, w, addend),
        ),
        name="matmul_all_reduce_twoshot",
        interpret=interpret,
    )


def _lookup(index: jax.Array, table: tuple[int, ...]) -> jax.Array:
    """`table[index]` for a static table and a traced scalar index."""
    out = jnp.int32(table[0])
    for k in range(1, len(table)):
        out = jnp.where(index == k, jnp.int32(table[k]), out)
    return out


def ring_layout(rows: int, cols: int, n: int) -> tuple[int, ...] | None:
    """(row blocks, column blocks, piece rows, piece columns, pieces) of a
    `[rows, cols]` tensor cut into `2n` tile-aligned ring blocks (as many
    column blocks as fit) of up to 8 pieces each; None if no grid fits."""
    col_splits = 2 * n
    while col_splits >= 1:
        row_splits = 2 * n // col_splits
        if (
            2 * n % col_splits == 0
            and cols % (col_splits * _LANES) == 0
            and rows % (row_splits * _ROW_TILE) == 0
        ):
            break
        col_splits //= 2
    else:
        return None
    height, width = rows // row_splits, cols // col_splits
    pieces = _MAX_RING_PIECES
    while pieces > 1:
        if height % (pieces * _ROW_TILE) == 0:
            return row_splits, col_splits, height // pieces, width, pieces
        if width % (pieces * _LANES) == 0:
            return row_splits, col_splits, height, width // pieces, pieces
        pieces //= 2
    return row_splits, col_splits, height, width, 1


def ring_rows_layout(rows: int, cols: int, n: int) -> tuple[int, ...] | None:
    """`ring_layout` with the `2n` ring blocks cut along rows only, so each
    device's reduced blocks are whole rows; None if the rows do not split
    into `2n` tile-aligned blocks."""
    if rows % (2 * n * _ROW_TILE) or cols % _LANES:
        return None
    height = rows // (2 * n)
    pieces = _MAX_RING_PIECES
    while pieces > 1:
        if height % (pieces * _ROW_TILE) == 0:
            return 2 * n, 1, height // pieces, cols, pieces
        if cols % (pieces * _LANES) == 0:
            return 2 * n, 1, height, cols // pieces, pieces
        pieces //= 2
    return 2 * n, 1, height, cols, 1


def ring_row_blocks(device: jax.Array, ring: tuple[int, ...]) -> tuple[Any, Any]:
    """The two of the `2n` row blocks (`ring_rows_layout`) that the device
    with mesh index `device` reduces, in the order its rows hold them: the
    first half's block of the ring position after it and the second half's
    block of the one before it. `device` may be traced (`lax.axis_index`)."""
    n = len(ring)
    pos = _lookup(device, tuple(ring.index(d) for d in range(n)))
    return lax.rem(pos + 1, n), n + lax.rem(pos + n - 1, n)


def ring_buffer_bytes(rows: int, cols: int, n: int, itemsize: int) -> float:
    """VMEM for one ring pass over `[rows, cols]`: the rows it reduces and
    its receive and sum buffers, each `(n - 1) / n` of them."""
    return rows * cols * itemsize * (1 + 2 * (n - 1) / n)


def ring_chunks(
    rows: int, cols: int, n: int, itemsize: int, budget: int | None = None
) -> int | None:
    """The fewest row chunks (a power of two) whose ring buffers fit in
    `budget` bytes of VMEM (`ring_vmem_budget` by default) and that each have
    a `ring_layout`; None if no count up to 16 does."""
    if budget is None:
        budget = ring_vmem_budget()
    chunks = 1
    while chunks <= _MAX_RING_CHUNKS:
        if rows % chunks == 0:
            part = rows // chunks
            buffers = ring_buffer_bytes(part, cols, n, itemsize)
            if buffers <= budget and ring_layout(part, cols, n) is not None:
                return chunks
        chunks *= 2
    return None


def _ring_gather_rider_kernel(x_in, r_in, o_hbm, r_out, *scratch, **params):
    *scratch, r_recv, r_send, r_local = scratch
    rider = (r_in, r_out, r_recv, r_send, r_local)
    _ring_kernel(x_in, o_hbm, *scratch, phase="gather", rider=rider, **params)


def _ring_kernel(
    x_in,
    o_hbm,
    *scratch,
    axis_name,
    n,
    ring,
    layout,
    chunks,
    phase="all",
    rider=None,
):
    # One pass reads the whole input from VMEM. In row chunks the input
    # stays in HBM and each pass stages the pieces it adds in `x_ref`.
    # `phase` "scatter" stops after the reduce-scatter, writing the device's
    # two blocks into its output; "gather" starts at the all-gather from
    # the device's two blocks in `x_in`, and moves `rider`'s blocks, each
    # whole, along with the first piece of each of its own.
    staged = chunks > 1
    if phase == "gather":
        recv_sems, send_sems, local_sems = scratch
        # The gather reads no summing buffers: it sends from `x_in`.
        x_ref = recv = acc = x_in
        load_sems = None
    elif staged:
        x_ref, recv, acc, recv_sems, send_sems, local_sems, load_sems = scratch
    else:
        recv, acc, recv_sems, send_sems, local_sems = scratch
        x_ref, load_sems = x_in, None
    row_splits, col_splits, piece_h, piece_w, pieces = layout
    whole = o_hbm if phase == "gather" else x_ref
    chunk_rows = whole.shape[0]
    block_h = chunk_rows // row_splits
    block_w = whole.shape[1] // col_splits
    me = lax.axis_index(axis_name)
    position = {device: k for k, device in enumerate(ring)}
    pos = _lookup(me, tuple(position[device] for device in range(n)))
    right = _lookup(pos, tuple(ring[(k + 1) % n] for k in range(n)))
    left = _lookup(pos, tuple(ring[(k - 1) % n] for k in range(n)))
    peers = (right, left)

    def piece(ref, d, c, k, row=0):
        """Piece `k` of the block of ring direction `d` and chunk `c`, rows
        counted from `row`."""
        b = d * n + c
        row = row + (b // col_splits) * block_h
        col = lax.rem(b, col_splits) * block_w
        if piece_h != block_h:
            row = row + k * piece_h
        else:
            col = col + k * piece_w
        return ref.at[
            pl.ds(pl.multiple_of(row, _ROW_TILE), piece_h),
            pl.ds(pl.multiple_of(col, _LANES), piece_w),
        ]

    # Direction 0 sends right and reduces chunk pos + 1, direction 1 sends
    # left and reduces chunk pos - 1. At reduce-scatter step s a device sends
    # its running sum of chunk rs(d, s) and receives the one of rs(d, s + 1);
    # at all-gather step s it sends chunk ag(d, s) and receives ag(d, s + 1).
    def rs(d, s):
        return lax.rem(pos + (-s if d == 0 else s) % n, n)

    def ag(d, s):
        return lax.rem(pos + (1 - s if d == 0 else s - 1) % n, n)

    def remote(src, dst, d, phase, s, k):
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=send_sems.at[phase, d],
            recv_sem=recv_sems.at[phase, d, s, k],
            device_id=(peers[d],),
            device_id_type=_MESH,
        )

    def mine(d, s, k, first_row):
        """This device's piece of step `s` into VMEM, for the sum."""
        assert load_sems is not None
        c = rs(d, s + 1)
        return pltpu.make_async_copy(
            piece(x_in, d, c, k, first_row),
            piece(x_ref, d, c, k),
            load_sems.at[d, s, k],
        )

    def output(d, c, k, first_row):
        return piece(o_hbm, d, c, k, first_row)

    def ag_send(d, s, k, first_row):
        out = output(d, ag(d, s), k, first_row)
        src = acc.at[d, n - 2, k] if s == 0 else out
        remote(src, out, d, 1, s, k).start()

    def reduced(d, k, first_row):
        """This device's reduced piece into its own output."""
        return pltpu.make_async_copy(
            acc.at[d, n - 2, k], output(d, ag(d, 0), k, first_row), local_sems.at[d]
        )

    def own_piece(ref, d, k):
        """Piece `k` of direction `d`'s block in a device's own rows: the
        reduce-scatter's output, the all-gather's input."""
        row, col = d * block_h, 0
        if piece_h != block_h:
            row += k * piece_h
        else:
            col = k * piece_w
        return ref.at[pl.ds(row, piece_h), pl.ds(col, piece_w)]

    def kept(d, k):
        """The reduce-scatter's sum of the device's piece into its output."""
        return pltpu.make_async_copy(
            acc.at[d, n - 2, k], own_piece(o_hbm, d, k), local_sems.at[d]
        )

    if phase == "gather":
        assert chunks == 1
        # The rider's two copies, if any: step `s`'s hop of chunk `c`'s block
        # (as `remote`'s), and the device's own block into its output.
        riders: list[tuple[Callable[..., Any], Callable[[int], Any]]] = []
        if rider is not None:
            r_in, r_out, r_recv, r_send, r_local = rider
            rider_h = r_out.shape[0] // (2 * n)

            def rider_block(ref, d, c=None):
                """The rider's block of direction `d`: in the device's own
                rows, or chunk `c`'s in the whole output."""
                b = d if c is None else d * n + c
                row = pl.multiple_of(b * rider_h, _ROW_TILE)
                return ref.at[pl.ds(row, rider_h)]

            def rider_hop(d, s, c, first=False):
                block = rider_block(r_out, d, c)
                return pltpu.make_async_remote_copy(
                    src_ref=rider_block(r_in, d) if first else block,
                    dst_ref=block,
                    send_sem=r_send.at[d],
                    recv_sem=r_recv.at[d, s],
                    device_id=(peers[d],),
                    device_id_type=_MESH,
                )

            def rider_own(d):
                return pltpu.make_async_copy(
                    rider_block(r_in, d), rider_block(r_out, d, ag(d, 0)), r_local.at[d]
                )

            riders.append((rider_hop, rider_own))

        util.local_barrier(left, right, double_barrier=True)
        for d in (0, 1):
            for hop, own in riders:
                hop(d, 0, ag(d, 0), first=True).start()
                own(d).start()
            for k in range(pieces):
                out = output(d, ag(d, 0), k, 0)
                remote(own_piece(x_in, d, k), out, d, 1, 0, k).start()
                pltpu.make_async_copy(
                    own_piece(x_in, d, k), out, local_sems.at[d]
                ).start()
        for s in range(n - 1):
            for hop, _ in riders:
                for d in (0, 1):
                    hop(d, s, ag(d, s + 1)).wait_recv()
                    if s < n - 2:
                        hop(d, s + 1, ag(d, s + 1)).start()
            for k in range(pieces):
                for d in (0, 1):
                    out = output(d, ag(d, s + 1), k, 0)
                    remote(out, out, d, 1, s, k).wait_recv()
                    if s < n - 2:
                        ag_send(d, s + 1, k, 0)
        for d in (0, 1):
            for hop, own in riders:
                own(d).wait()
                for s in range(n - 1):
                    hop(d, s, ag(d, s)).wait_send()
            for k in range(pieces):
                out = output(d, ag(d, 0), k, 0)
                pltpu.make_async_copy(
                    own_piece(x_in, d, k), out, local_sems.at[d]
                ).wait()
                for s in range(n - 1):
                    out = output(d, ag(d, s), k, 0)
                    remote(out, out, d, 1, s, k).wait_send()
        return

    for chunk in range(chunks):
        first_row = chunk * chunk_rows
        # Staged, the pieces to add load in the order the steps use them
        # while the first hop goes out straight from HBM; the previous pass
        # has finished reading the VMEM copy.
        if staged:
            for s in range(n - 1):
                for k in range(pieces):
                    for d in (0, 1):
                        mine(d, s, k, first_row).start()
        if chunk == 0:
            # Only the neighbours write into this device's buffers. A later
            # pass needs no barrier: the previous one ended with every piece
            # gathered, so both neighbours had read what was sent to them.
            util.local_barrier(left, right, double_barrier=True)
        for d in (0, 1):
            for k in range(pieces):
                first = piece(x_in, d, rs(d, 0), k, first_row)
                remote(first, recv.at[d, 0, k], d, 0, 0, k).start()
        for s in range(n - 1):
            for k in range(pieces):
                for d in (0, 1):
                    remote(recv.at[d, s, k], recv.at[d, s, k], d, 0, s, k).wait_recv()
                    if staged:
                        mine(d, s, k, first_row).wait()
                    own = piece(x_ref, d, rs(d, s + 1), k)[...].astype(jnp.float32)
                    total = recv[d, s, k].astype(jnp.float32) + own
                    acc[d, s, k] = total.astype(acc.dtype)
                    if s < n - 2:
                        remote(
                            acc.at[d, s, k], recv.at[d, s + 1, k], d, 0, s + 1, k
                        ).start()
                    elif phase == "scatter":
                        kept(d, k).start()
                    else:
                        reduced(d, k, first_row).start()
                        ag_send(d, 0, k, first_row)
        if phase == "scatter":
            for d in (0, 1):
                for k in range(pieces):
                    kept(d, k).wait()
                    for s in range(n - 1):
                        recv_d = recv.at[d, s, k]
                        remote(recv_d, recv_d, d, 0, s, k).wait_send()
            continue
        for s in range(n - 1):
            for k in range(pieces):
                for d in (0, 1):
                    out = output(d, ag(d, s + 1), k, first_row)
                    remote(out, out, d, 1, s, k).wait_recv()
                    if s < n - 2:
                        ag_send(d, s + 1, k, first_row)
        for d in (0, 1):
            for k in range(pieces):
                reduced(d, k, first_row).wait()
                for s in range(n - 1):
                    remote(recv.at[d, s, k], recv.at[d, s, k], d, 0, s, k).wait_send()
                    out = output(d, ag(d, s), k, first_row)
                    remote(out, out, d, 1, s, k).wait_send()


def all_reduce_ring_shard(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    ring: tuple[int, ...],
    collective_id: int,
    vmem_budget: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: `x` `[T, D]` summed over the `num_devices` of the
    mesh axis `axis_name` by a bidirectional ring all-reduce.

    `ring` lists the mesh indices in ring order, best with each neighbour one
    link away. Needs `ring_chunks` of `x` within `vmem_budget`
    (`ring_vmem_budget` by default).
    `collective_id` picks the barrier semaphore: kernels that can run in one
    program need distinct ids.
    """
    n = num_devices
    assert sorted(ring) == list(range(n)), ring
    rows, cols = x.shape
    chunks = ring_chunks(rows, cols, n, x.dtype.itemsize, vmem_budget)
    if chunks is None:
        raise ValueError(f"ring all-reduce cannot split {x.shape} {2 * n} ways")
    layout = ring_layout(rows // chunks, cols, n)
    assert layout is not None
    staged = chunks > 1
    _, _, piece_h, piece_w, pieces = layout
    return pl.pallas_call(
        functools.partial(
            _ring_kernel,
            axis_name=axis_name,
            n=n,
            ring=tuple(ring),
            layout=layout,
            chunks=chunks,
        ),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        cost_estimate=_cost_estimate(x, n, oneshot=False),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[_HBM if staged else pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=_HBM,
            scratch_shapes=[
                *([pltpu.VMEM((rows // chunks, cols), x.dtype)] if staged else []),
                pltpu.VMEM((2, n - 1, pieces, piece_h, piece_w), x.dtype),
                pltpu.VMEM((2, n - 1, pieces, piece_h, piece_w), x.dtype),
                pltpu.SemaphoreType.DMA((2, 2, n - 1, pieces)),
                pltpu.SemaphoreType.DMA((2, 2)),
                pltpu.SemaphoreType.DMA((2,)),
                *([pltpu.SemaphoreType.DMA((2, n - 1, pieces))] if staged else []),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_limit(interpret),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="all_reduce_ring",
    )(x)


def _ring_rows_call(
    x: jax.Array,
    rows: int,
    phase: str,
    *,
    axis_name: str,
    n: int,
    ring: tuple[int, ...],
    collective_id: int,
    interpret: bool,
    rider: jax.Array | None = None,
) -> Any:
    """One phase of the ring over `rows` whole rows (`ring_rows_layout`).
    The gather may carry `rider`, a second tensor of the same rows."""
    assert sorted(ring) == list(range(n)), ring
    cols = x.shape[1]
    layout = ring_rows_layout(rows, cols, n)
    if layout is None:
        raise ValueError(f"ring cannot split {rows} rows {2 * n} ways")
    _, _, piece_h, piece_w, pieces = layout
    sends = (n - 1) / n
    if phase == "scatter":
        # The whole input sits in VMEM with the receive and sum buffers.
        need = ring_buffer_bytes(rows, cols, n, x.dtype.itemsize)
        if need > ring_vmem_budget():
            raise ValueError(
                f"ring reduce-scatter of {x.shape} {x.dtype} needs "
                f"{need / 2**20:.1f} MiB of VMEM, over the ring's "
                f"{ring_vmem_budget() / 2**20:.0f} MiB (`ring_vmem_budget`)"
            )
        out_rows = rows // n
        scratch = [
            pltpu.VMEM((2, n - 1, pieces, piece_h, piece_w), x.dtype),
            pltpu.VMEM((2, n - 1, pieces, piece_h, piece_w), x.dtype),
        ]
    else:
        out_rows = rows
        scratch = []
    whole = jax.ShapeDtypeStruct((rows, cols), x.dtype)
    kernel: Callable[..., None] = _ring_kernel
    params: dict[str, Any] = {"phase": phase}
    inputs = [x]
    out_shape = [jax.ShapeDtypeStruct((out_rows, cols), x.dtype)]
    sems = [
        pltpu.SemaphoreType.DMA((2, 2, n - 1, pieces)),
        pltpu.SemaphoreType.DMA((2, 2)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    remote_bytes = sends * nbytes(whole)
    if rider is not None:
        if phase != "gather" or rider.ndim != 2 or rider.shape[0] != x.shape[0]:
            raise ValueError(
                "only the gather carries a rider, [rows, C] of the same rows: "
                f"got {rider.shape} for {x.shape}"
            )
        if rider.shape[1] % _LANES:
            raise ValueError(f"rider width {rider.shape[1]} is not lane aligned")
        # A rider block's DMAs need whole tiles of its dtype: 8 rows of 32
        # bits, 32 of 8 bits. An int8 rider in 16-row blocks halted a v6e
        # core on a DMA bounds check.
        tile = 256 // jax.dtypes.itemsize_bits(rider.dtype)
        if (rows // (2 * n)) % tile:
            raise ValueError(
                f"rider {rider.dtype} blocks of {rows // (2 * n)} rows are not "
                f"whole tiles of {tile} rows"
            )
        kernel, params = _ring_gather_rider_kernel, {}
        inputs.append(rider)
        out_shape.append(jax.ShapeDtypeStruct((rows, rider.shape[1]), rider.dtype))
        sems += [
            pltpu.SemaphoreType.DMA((2, n - 1)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ]
        remote_bytes += sends * rows * rider.shape[1] * rider.dtype.itemsize
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        functools.partial(
            kernel,
            axis_name=axis_name,
            n=n,
            ring=tuple(ring),
            layout=layout,
            chunks=1,
            **params,
        ),
        out_shape=out_shape,
        cost_estimate=estimate(
            flops=(n - 1) * whole.size / n if phase == "scatter" else 0,
            bytes_accessed=sum(map(nbytes, inputs)) + sum(map(nbytes, out_shape)),
            remote_bytes_transferred=remote_bytes,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[vmem] * len(inputs),
            out_specs=[_HBM] * len(inputs),
            scratch_shapes=[*scratch, *sems],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_limit(interpret),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"ring_{phase}",
    )(*inputs)
    return out[0] if rider is None else tuple(out)


def reduce_scatter_ring_shard(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    ring: tuple[int, ...],
    collective_id: int,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: the reduce-scatter of `all_reduce_ring_shard`
    over blocks of whole rows. Returns `[T / n, D]`: this device's two
    blocks of the sum (`ring_row_blocks`), each `T / (2n)` rows. Needs
    `ring_rows_layout(T, D, n)`."""
    return _ring_rows_call(
        x,
        x.shape[0],
        "scatter",
        axis_name=axis_name,
        n=num_devices,
        ring=ring,
        collective_id=collective_id,
        interpret=interpret,
    )


def _produce_scatter_kernel(
    *refs, load, prepare, finish, operands, scratch, axis_name, n, ring, layout, group
):
    ins = refs[:operands]
    o_hbm = refs[operands]
    work = refs[operands + 1 : operands + 1 + scratch]
    first, cur, recv, acc, recv_sems, send_sems, local_sems = refs[
        operands + 1 + scratch :
    ]
    _, _, piece_h, piece_w, pieces = layout
    block_h = first.shape[0] // (2 * group)
    me = lax.axis_index(axis_name)
    pos = _lookup(me, tuple(ring.index(device) for device in range(n)))
    right = _lookup(pos, tuple(ring[(k + 1) % n] for k in range(n)))
    left = _lookup(pos, tuple(ring[(k - 1) % n] for k in range(n)))
    peers = (right, left)

    def starts(j):
        """The first rows of the blocks that production `j` computes: for
        each of its `group` steps `s`, the two blocks (one per direction)
        whose sums the reduce-scatter adds this device's part to at step
        `s - 1` (step 0's are the first hop's), as `_ring_kernel`'s `rs`."""
        return tuple(
            (d * n + lax.rem(pos + (-s if d == 0 else s) % n, n)) * block_h
            for s in range(j * group, (j + 1) * group)
            for d in (0, 1)
        )

    def part(ref, d, k, i=0):
        """Piece `k` of direction `d`'s block of a production's `i`-th step,
        in a buffer holding its blocks in `starts` order."""
        row, col = (2 * i + d) * block_h, 0
        if piece_h != block_h:
            row += k * piece_h
        else:
            col = k * piece_w
        return ref.at[pl.ds(row, piece_h), pl.ds(col, piece_w)]

    def remote(src, dst, d, s, k):
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=send_sems.at[d],
            recv_sem=recv_sems.at[d, s, k],
            device_id=(peers[d],),
            device_id_type=_MESH,
        )

    # Production `j` writes the blocks of steps `j * group` to
    # `(j + 1) * group - 1`: into `first` for the first, which holds the
    # first hop's blocks, sent from there while the later steps run, and
    # into `cur` after. Its `finish` runs in the step that first adds its
    # blocks, and with `group` above 1 its `prepare` in the step after the
    # previous production's `finish`, so the steps between hold half of a
    # production each. Its inputs load right after the previous `prepare`.
    productions = n // group

    def begin(j):
        prepare(*ins, *work, starts=starts(j), slot=j % 2)
        if j + 1 < productions:
            load(*ins, *work, starts=starts(j + 1), slot=(j + 1) % 2)

    load(*ins, *work, starts=starts(0), slot=0)
    begin(0)
    finish(*ins, *work, slot=0, out=first)
    util.local_barrier(left, right, double_barrier=True)
    for d in (0, 1):
        for k in range(pieces):
            remote(part(first, d, k), recv.at[d, 0, k], d, 0, k).start()
    for s in range(n - 1):
        j, i = divmod(s + 1, group)
        if i == 0:
            if group == 1:
                begin(j)
            finish(*ins, *work, slot=j % 2, out=cur)
        elif i == 1 and j + 1 < productions:
            begin(j + 1)
        mine = first if j == 0 else cur
        for k in range(pieces):
            for d in (0, 1):
                remote(recv.at[d, s, k], recv.at[d, s, k], d, s, k).wait_recv()
                own = part(mine, d, k, i)[...].astype(jnp.float32)
                total = recv[d, s, k].astype(jnp.float32) + own
                acc[d, s, k] = total.astype(acc.dtype)
                if s < n - 2:
                    remote(acc.at[d, s, k], recv.at[d, s + 1, k], d, s + 1, k).start()
                else:
                    pltpu.make_async_copy(
                        acc.at[d, s, k], part(o_hbm, d, k), local_sems.at[d]
                    ).start()
    for d in (0, 1):
        for k in range(pieces):
            pltpu.make_async_copy(
                acc.at[d, n - 2, k], part(o_hbm, d, k), local_sems.at[d]
            ).wait()
            for s in range(n - 1):
                recv_d = recv.at[d, s, k]
                remote(recv_d, recv_d, d, s, k).wait_send()


def produce_scatter_vmem_bytes(
    operands: Sequence[jax.Array],
    in_specs: Sequence[Any],
    out: jax.ShapeDtypeStruct,
    n: int,
    group: int,
    scratch_shapes: Sequence[Any] = (),
) -> int:
    """VMEM that `produce_reduce_scatter_ring_shard` allocates: the operands
    `in_specs` place in VMEM, the caller's VMEM scratch, the two production
    buffers of `group` steps' blocks, and the receive and sum buffers."""

    def in_vmem(x: Any) -> bool:
        return getattr(x, "memory_space", None) == pltpu.VMEM

    placed = sum(
        nbytes(a) for a, spec in zip(operands, in_specs, strict=True) if in_vmem(spec)
    )
    scratch = sum(nbytes(s) for s in scratch_shapes if in_vmem(s))
    rows, cols = out.shape
    blocks = (2 * group + 2 * (n - 1)) * rows // n
    return placed + scratch + nbytes(jax.ShapeDtypeStruct((blocks, cols), out.dtype))


def produce_reduce_scatter_ring_shard(
    load: Callable[..., None],
    prepare: Callable[..., None],
    finish: Callable[..., None],
    operands: Sequence[jax.Array],
    in_specs: Sequence[Any],
    out: jax.ShapeDtypeStruct,
    *,
    axis_name: str,
    num_devices: int,
    ring: tuple[int, ...],
    collective_id: int,
    cost_estimate: pl.CostEstimate,
    name: str,
    group: int = 1,
    scratch_shapes: Sequence[Any] = (),
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: `reduce_scatter_ring_shard` of the `[T, D]`
    tensor `out` that this device computes, in the kernel that computes it,
    the row blocks of `group` ring steps at a time (two per step, `2 *
    group` blocks of `T / (2n)` rows) in the order the ring adds them.
    Returns this device's `[T / n, D]` rows of the sum, as
    `reduce_scatter_ring_shard`.

    `load(*operand_refs, *scratch_refs, starts, slot)` starts the copies of
    the inputs of the rows `[start, start + T / (2n))` for each of the
    `2 * group` `starts` into slot `slot` (0 or 1) of the scratch;
    `prepare(..., starts, slot)` waits for them and computes the first part
    of those rows' output into the scratch, and `finish(..., slot, out)`
    the rest, writing the rows in `starts` order into the
    `[2 * group * T / (2n), D]` VMEM ref `out`. Each part runs while the
    previous step's sums cross the links; a larger `group` computes taller
    blocks, which ran faster on a v6e's MXU (measured), and with `group` 2
    every step holds one part. `in_specs` places the operands;
    `cost_estimate` counts the computation with its operands. Needs
    `ring_rows_layout(T, D, n)` and `group` dividing `n`. Raises ValueError
    when its VMEM (`produce_scatter_vmem_bytes`) is over
    `vmem_limit_bytes`, by default half the chip's.
    """
    n = num_devices
    assert sorted(ring) == list(range(n)), ring
    assert n % group == 0, (n, group)
    rows, cols = out.shape
    layout = ring_rows_layout(rows, cols, n)
    if layout is None:
        raise ValueError(f"ring cannot split {rows} rows {2 * n} ways")
    _, _, piece_h, piece_w, pieces = layout
    ring_buffer = pltpu.VMEM((2, n - 1, pieces, piece_h, piece_w), out.dtype)
    limit = None if interpret else vmem_limit_bytes
    cap = chip_vmem_bytes() // 2 if vmem_limit_bytes is None else vmem_limit_bytes
    need = produce_scatter_vmem_bytes(operands, in_specs, out, n, group, scratch_shapes)
    if need > cap:
        raise ValueError(
            f"{name}: ring reduce-scatter producing {out.shape} with group "
            f"{group} needs {need / 2**20:.1f} MiB of VMEM, over its "
            f"{cap / 2**20:.0f} MiB limit"
        )
    return pl.pallas_call(
        functools.partial(
            _produce_scatter_kernel,
            load=load,
            prepare=prepare,
            finish=finish,
            operands=len(operands),
            scratch=len(scratch_shapes),
            axis_name=axis_name,
            n=n,
            ring=tuple(ring),
            layout=layout,
            group=group,
        ),
        out_shape=jax.ShapeDtypeStruct((rows // n, cols), out.dtype),
        cost_estimate=estimate(
            flops=cost_estimate.flops + (n - 1) * rows * cols / n,
            transcendentals=cost_estimate.transcendentals,
            bytes_accessed=cost_estimate.bytes_accessed + nbytes(out) // n,
            remote_bytes_transferred=(n - 1) * nbytes(out) / n,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=list(in_specs),
            out_specs=_HBM,
            scratch_shapes=[
                *scratch_shapes,
                pltpu.VMEM((group * rows // n, cols), out.dtype),
                pltpu.VMEM((group * rows // n, cols), out.dtype),
                ring_buffer,
                ring_buffer,
                pltpu.SemaphoreType.DMA((2, n - 1, pieces)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_limit(interpret) if limit is None else limit,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=name,
    )(*operands)


def all_gather_ring_shard(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    ring: tuple[int, ...],
    collective_id: int,
    interpret: bool = False,
    rider: jax.Array | None = None,
) -> Any:
    """Inside `shard_map`: the inverse of `reduce_scatter_ring_shard`'s
    split. `x` `[T / n, D]` holds this device's two row blocks; returns the
    `[T, D]` tensor of every device's blocks in place. With `rider`, a 2D
    `[T / n, C]` tensor of the same rows (`C` lane aligned, its `T / (2n)`
    row blocks whole tiles of its dtype), the
    same ring steps gather it too, and both come back as a pair."""
    return _ring_rows_call(
        x,
        x.shape[0] * num_devices,
        "gather",
        axis_name=axis_name,
        n=num_devices,
        ring=ring,
        collective_id=collective_id,
        interpret=interpret,
        rider=rider,
    )


def _take_rows_kernel(x_hbm, o_hbm, sems, *, axis_name, ring, height):
    blocks = ring_row_blocks(lax.axis_index(axis_name), ring)
    copies = [
        pltpu.make_async_copy(
            x_hbm.at[pl.ds(b * height, height)],
            o_hbm.at[pl.ds(i * height, height)],
            sems.at[i],
        )
        for i, b in enumerate(blocks)
    ]
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


def take_ring_rows(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    ring: tuple[int, ...],
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: this device's two row blocks of `x` `[T, ...]`
    (`ring_row_blocks`), as `reduce_scatter_ring_shard` would leave them.
    A kernel: the device's mesh index is a kernel value (with the pinned
    `libtpu` on a v6e-8, XLA didn't partition a program with a
    `partition-id` outside a kernel)."""
    assert sorted(ring) == list(range(num_devices)), ring
    rows = x.shape[0]
    assert rows % (2 * num_devices) == 0, rows
    height = rows // (2 * num_devices)
    return pl.pallas_call(
        functools.partial(
            _take_rows_kernel, axis_name=axis_name, ring=tuple(ring), height=height
        ),
        out_shape=jax.ShapeDtypeStruct((2 * height, *x.shape[1:]), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[_HBM],
            out_specs=_HBM,
            scratch_shapes=[pltpu.SemaphoreType.DMA((2,))],
        ),
        cost_estimate=estimate(bytes_accessed=2 * nbytes(x) // num_devices),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="take_ring_rows",
    )(x)
