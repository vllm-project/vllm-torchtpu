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
"""Topology-staged collectives over the 32 TensorCores of a 2x2x4 tpu7x slice.

A device is (core, x, y, z): two TensorCores per chip, chips on a 2x2x4 torus.
XLA's all-gather of a decode-sized block over 32 devices is a 31-step ring; a
one-shot kernel (every rank DMAs its block to every peer) is limited by the
multi-hop torus traffic and sends each block across a chip boundary twice,
once per core. Here data moves in a few stages, each over one group of axes:
a rank exchanges what it holds with the other members of its group, so every
stage multiplies the blocks held by the group size. With stages (z), (x, y),
(core) the z ring moves single blocks, the four chips of an x-y plane then
exchange theirs, and the die-to-die link takes the largest transfer.

Blocks are staged in "q order", the first stage's axes varying fastest, so
each stage sends one contiguous range of blocks per peer. Every rank of the
EP mesh gets a table row (`layout`): its q, the mesh index of each peer of
each stage (offset d = 1 .. g-1 in the stage's mixed-radix index) and those
peers' q. The output is copied to mesh order when it differs from q order.

all_reduce sums an [r, h] partial: its h columns are 32 blocks, block q owned
by the rank whose q it is. A reduce-scatter runs the stages in reverse (each
stage halves or quarters the columns a rank holds; the rank sums, in f32, the
peers' copies of its own columns and rounds to bf16), then the all-gather
stages spread the reduced blocks. Each block is summed by its owner only, so
every rank ends with the same values; the order differs from XLA's ring, so
the sums are not bit-identical to it.

Protocol: at entry every rank signals the barrier semaphore once on each peer
and waits for as many signals before its first remote copy, so every peer is
inside the kernel and its buffers are live; the default all-device entry
barrier is skipped for that reason. A stage's copies land in the sender's own
block range, each peer on its own semaphore, and a stage starts only after
the previous stage's receives. Every send is waited before exit.

The data is split into lanes (row ranges of an all-reduce, column ranges of
a gather) that run the stages independently, round-robin: while one lane
waits for a stage's receives and sums them, the others' copies are in flight.
"""

import dataclasses
import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NUM_DEVICES = 32
AXIS_SIZES = {"core": 2, "x": 2, "y": 2, "z": 4}
# Each stage is a tuple of axes. Chained bf16 gathers of 2 rows of 8192 per
# device, us per call: z | x,y | core 17.2-18.5, z | y | x | core 20.1-22.0,
# z,x,y | core 20.4-22.6, core | x | y | z 36.5-37.1, XLA's ring 42.5.
DEFAULT_STAGES = (("z",), ("x", "y"), ("core",))
# Interleaved pipelines: row lanes of an all-reduce, column lanes of a gather.
# Per call in a Qwen3.8-2.4T decode step on a 2x2x4 slice, one lane vs these
# defaults: AR bf16[64,8192] 29.5 vs 25.6 us, AG of 2 rows of 8192 per rank
# 16.3 vs 15.3 us, of 4 rows 25.0 vs 21.2 us. Chained AR [128, 8192] calls
# with the operand in HBM: lanes of 64 / 32 / 16 rows 43.1-43.5 / 40.3-41.8 /
# 39.8-40.0 us; chained 4-row gathers, 4 / 8 / 16 lanes 23.2-24.3 /
# 24.0-24.1 / 25.8-26.3 us.
ALL_REDUCE_LANE_ROWS = 16
ALL_GATHER_LANES = 4
ALL_GATHER_COLLECTIVE_ID = 7
ALL_REDUCE_COLLECTIVE_ID = 8
_MESH = pl.DeviceIdType.MESH
_ROW_WIDTH = 64
# Of tpu7x's 64 MiB of VMEM per TensorCore (the only chip admitted: 2x2x4
# slices of two-core chips).
_VMEM_LIMIT_BYTES = 48 << 20
# The limit of a gather that streams a `Side`'s weights beside it.
SIDE_VMEM_LIMIT_BYTES = 60 << 20
# Headroom under the limit for Mosaic's own scratch.
_VMEM_SLACK_BYTES = 8 << 20
# Mosaic's exit check of each DMA semaphore costs four dependent bundles per
# semaphore, serial at the end of the kernel: 152 semaphores in a 64-row
# all-reduce tail, 108 in the decode MoE output gather. Skipped, because
# every kernel here (and its Side or Epilogue) waits each DMA it starts, as
# any kernel added here must.
_DISABLE_SEMAPHORE_CHECKS = True


def _size(stage: Sequence[str]) -> int:
    return int(np.prod([AXIS_SIZES[a] for a in stage]))


def _q_index(c: dict[str, int], stages) -> int:
    q, stride = 0, 1
    for stage in stages:
        for a in stage:
            q += c[a] * stride
            stride *= AXIS_SIZES[a]
    return q


def chip_peer(row, stages=DEFAULT_STAGES):
    """The mesh index of the other TensorCore of this rank's chip, from its
    `layout` row: the peer of the stage that is ("core",) alone."""
    lay, _ = _stage_layout(stages)
    return row[lay[list(stages).index(("core",))][1]]


def core_of(row, stages=DEFAULT_STAGES):
    """This rank's TensorCore on its chip (0 or 1), from its q (row[0])."""
    stride = 1
    for stage in stages:
        for a in stage:
            if a == "core":
                return (row[0] // stride) % AXIS_SIZES["core"]
            stride *= AXIS_SIZES[a]
    raise ValueError(f"stages {stages} have no core axis")


def unsupported_reason(devices) -> str | None:
    """Why the devices are not the 32 TensorCores of a 2x2x4 slice, or None."""
    if len(devices) != NUM_DEVICES:
        return f"{len(devices)} devices, not {NUM_DEVICES}"
    if any(getattr(d, "coords", None) is None for d in devices):
        return "the devices have no torus coordinates"
    axes = [sorted({int(d.coords[a]) for d in devices}) for a in range(3)]
    if tuple(map(len, axes)) != (2, 2, 4):
        return f"chip coordinates {axes} are not a 2x2x4 torus"
    seen = {(*map(int, d.coords), int(d.core_on_chip)) for d in devices}
    if len(seen) != NUM_DEVICES or {c[3] for c in seen} != {0, 1}:
        return "devices are not two TensorCores on each of 16 chips"
    return None


def device_coords(devices) -> list[dict[str, int]]:
    """(core, x, y, z) of each device, 0-based, for devices that pass
    `unsupported_reason`."""
    if reason := unsupported_reason(devices):
        raise ValueError(reason)
    axes = [sorted({int(d.coords[a]) for d in devices}) for a in range(3)]
    return [
        dict(
            core=int(d.core_on_chip),
            x=axes[0].index(int(d.coords[0])),
            y=axes[1].index(int(d.coords[1])),
            z=axes[2].index(int(d.coords[2])),
        )
        for d in devices
    ]


def layout(coords: Sequence[dict[str, int]], stages=DEFAULT_STAGES):
    """Per mesh index m: (int32 table [32, 64] whose row m is rank m's q, its
    peers' mesh indices stage by stage, then those peers' q; the q of every
    mesh index)."""
    if sorted(a for st in stages for a in st) != sorted(AXIS_SIZES):
        raise ValueError(f"stages {stages} must name each axis once")
    where = {tuple(sorted(c.items())): m for m, c in enumerate(coords)}
    npeer = sum(_size(st) - 1 for st in stages)
    table = np.zeros((NUM_DEVICES, _ROW_WIDTH), np.int32)
    qs = []
    for m, c in enumerate(coords):
        peers, peer_qs = [], []
        for stage in stages:
            g = _size(stage)
            idx, stride = 0, 1
            for a in stage:
                idx += c[a] * stride
                stride *= AXIS_SIZES[a]
            for d in range(1, g):
                j, pc = (idx + d) % g, dict(c)
                for a in stage:
                    pc[a], j = j % AXIS_SIZES[a], j // AXIS_SIZES[a]
                peers.append(where[tuple(sorted(pc.items()))])
                peer_qs.append(_q_index(pc, stages))
        qs.append(_q_index(c, stages))
        table[m, : 1 + 2 * npeer] = [qs[-1], *peers, *peer_qs]
    return table, tuple(qs)


def _stage_layout(stages):
    """[(group size, first peer column)] and the peer count."""
    out, col = [], 1
    for stage in stages:
        out.append((_size(stage), col))
        col += _size(stage) - 1
    return out, col - 1


def _semaphores(stages, lanes=1):
    g = max(_size(st) for st in stages) - 1
    return pltpu.SemaphoreType.DMA((lanes, len(stages), g))


def _signal_peers(row, npeer):
    barrier = pltpu.get_barrier_semaphore()
    for c in range(npeer):
        pl.semaphore_signal(barrier, 1, device_id=(row[1 + c],), device_id_type=_MESH)
    return barrier


def _interleave(programs):
    """Runs lane programs (generators that yield after starting each
    exchange) round-robin, so one lane's transfers are in flight while
    another waits and sums. Returns the sends each program started."""
    programs = list(programs)
    sends = [[] for _ in programs]
    live = list(range(len(programs)))
    while live:
        for i in list(live):
            try:
                sends[i].extend(next(programs[i]))
            except StopIteration:
                live.remove(i)
    return sends


def _when(live, body) -> None:
    """body() under `pl.when(live)`, or unconditionally when live is None."""
    if live is None:
        body()
    else:
        pl.when(live)(body)


def _started(copies, live) -> list:
    """The copies, started: each as it is built (`copies` is lazy) or, with
    `live`, all of them under `pl.when(live)`."""
    if live is None:
        started = []
        for copy in copies:
            copy.start()
            started.append(copy)
        return started
    copies = list(copies)

    @pl.when(live)
    def _():
        for copy in copies:
            copy.start()

    return copies


def _gather_stages(row, blocks, stages, send_sems, recv_sems, live=None):
    """Lane program of the all-gather stages over blocks(lo, n), a ref of n
    blocks from lo: this rank holds block row[0] on entry and every block on
    exit. With `live` (a traced bool, the same on every rank) the copies
    start and are waited only where it holds; the descriptors are built
    outside it, so the caller can wait the sends under the same condition."""
    q = row[0]
    held = 1
    for s, (g, col) in enumerate(_stage_layout(stages)[0]):
        mine = blocks((q // held) * held, held)
        copies = _started(
            (
                pltpu.make_async_remote_copy(
                    mine,
                    mine,
                    send_sems.at[s, k],
                    recv_sems.at[s, k],
                    device_id=(row[col + k],),
                    device_id_type=_MESH,
                )
                for k in range(g - 1)
            ),
            live,
        )
        yield copies
        some = blocks(0, held)

        def receive(s=s, g=g, some=some):
            for k in range(g - 1):
                pltpu.make_async_copy(some, some, recv_sems.at[s, k]).wait()

        _when(live, receive)
        held *= g


def _all_gather_kernel(
    produce,
    n_operands,
    row,
    *refs,
    stages,
    perm,
    lanes,
    side=None,
    valid=False,
):
    """`produce` writes this rank's block (into a [r, h] ref) from the
    kernel's operands and scratch while the entry barrier's signals fly; the
    stages then gather every rank's block into o_ref ([32, r, h]). With a
    `Side`, its program runs beside them and writes the kernel's only output
    from the gathered blocks, which stay in VMEM scratch in q order (see
    `Side`). With `valid`, the first ref is the side's valid-row count."""
    n_valid, refs = (refs[0], refs[1:]) if valid else (None, refs)
    n_side_in = len(side.operands) if side is not None else 0
    n_out = len(side.out_shapes) if side is not None else 1
    operands, refs = refs[:n_operands], refs[n_operands:]
    side_in, refs = refs[:n_side_in], refs[n_side_in:]
    o_refs, refs = refs[:n_out], refs[n_out:]
    o_ref, (send_sems, recv_sems), rest = o_refs[0], refs[:2], refs[2:]
    if side is not None:
        n_side_scratch = len(side.scratch_shapes)
        side_scratch, rest = (
            rest[len(rest) - n_side_scratch :],
            rest[: len(rest) - n_side_scratch],
        )
        # The gathered blocks, in q order.
        stg, scratch = rest[0], rest[1:]
    else:
        stg, scratch = (rest[0], rest[1:]) if perm is not None else (o_ref, rest)
    _, npeer = _stage_layout(stages)
    side_prog = None
    if side is not None:
        # The side's DMAs first: a stream it waits on later starts sooner.
        kwargs = {"row": row} if side.with_row else {}
        if valid:
            kwargs["n_valid"] = n_valid
        side_prog = side.program(*side_in, *side_scratch, *o_refs, **kwargs)
        next(side_prog)
    barrier = _signal_peers(row, npeer)
    produce(*operands, *scratch, stg.at[row[0]])
    if side_prog is not None:
        next(side_prog)  # the side's work before its first step
    pl.semaphore_wait(barrier, npeer)
    w = stg.shape[2] // lanes

    def lane_blocks(lane):
        return lambda lo, n: stg.at[pl.ds(lo, n), :, pl.ds(lane * w, w)]

    programs = [
        _gather_stages(
            row, lane_blocks(lane), stages, send_sems.at[lane], recv_sems.at[lane]
        )
        for lane in range(lanes)
    ]
    if side_prog is None:
        sends = sum(_interleave(programs), [])
        if perm is not None:
            for m in range(NUM_DEVICES):
                o_ref[m] = stg[perm[m]]
    else:

        def side_steps():
            while (step := next(side_prog)) is not GATHERED:
                yield step

        sends = sum(_interleave([*programs, side_steps()]), [])
        # Every lane has received its last stage: hand the side the blocks.
        qs = perm or tuple(range(NUM_DEVICES))
        try:
            side_prog.send(lambda m: stg.at[qs[m]])
        except StopIteration:
            pass
        else:
            raise RuntimeError("a Side program must return after GATHERED")
    for copy in sends:
        copy.wait_send()


def _padded_block_bytes(shape: Sequence[int], dtype) -> int:
    """VMEM bytes of one [r, h] block: rows to whole sublane tiles (16 for
    bf16), lanes to 128."""
    itemsize = np.dtype(dtype).itemsize
    sublanes = 8 * max(1, 4 // itemsize)
    rows = -(-shape[0] // sublanes) * sublanes
    lanes = -(-shape[1] // 128) * 128
    return rows * lanes * itemsize


def all_gather_fits(
    shape: Sequence[int],
    dtype,
    qs: Sequence[int],
    extra_bytes: int = 0,
    vmem_limit_bytes: int = _VMEM_LIMIT_BYTES,
) -> bool:
    """Whether `all_gather` of a block of `shape` fits `vmem_limit_bytes`:
    the block, the gathered output and, when q order is not mesh order, the
    staging copy all live in VMEM, beside `extra_bytes` of a
    `produce_and_all_gather` producer's (and `Side`'s) VMEM."""
    copies = 1 + NUM_DEVICES * (1 if tuple(qs) == tuple(range(NUM_DEVICES)) else 2)
    need = copies * _padded_block_bytes(shape, dtype) + extra_bytes
    return need <= vmem_limit_bytes - _VMEM_SLACK_BYTES


def all_gather(
    x: jax.Array,
    row: jax.Array,
    qs: Sequence[int],
    *,
    stages=DEFAULT_STAGES,
    lanes: int = ALL_GATHER_LANES,
    collective_id: int = ALL_GATHER_COLLECTIVE_ID,
) -> jax.Array:
    """This rank's block x ([r, h]) gathered from the 32 ranks of the mesh
    axis -> [32, r, h] in mesh order. Call inside shard_map over that axis;
    row: this rank's int32 row of `layout(coords, stages)`, qs its q list.
    The block must pass `all_gather_fits`. Its columns run in `lanes`
    interleaved pipelines (one when h does not split into lanes of whole
    128-lane tiles)."""

    def copy_in(x_ref, block):
        block[...] = x_ref[...]

    return produce_and_all_gather(
        copy_in,
        (x,),
        [pl.BlockSpec(memory_space=pltpu.VMEM)],
        x.shape,
        x.dtype,
        row,
        qs,
        stages=stages,
        lanes=lanes,
        collective_id=collective_id,
    )


# What a `Side` program yields when it needs the gathered blocks.
GATHERED = object()


@dataclasses.dataclass(frozen=True)
class Side:
    """Work a `produce_and_all_gather` kernel runs beside its gather, which
    then writes the kernel's outputs from the gathered blocks: `operands` (laid
    out by `in_specs`) and VMEM/semaphore `scratch_shapes` are its own;
    `out_shapes` are the kernel's outputs', in VMEM unless `out_specs` says
    otherwise: outputs in HBM (`pltpu.HBM` shapes, `pl.ANY` specs) written
    by the program's own DMAs as they are final spare the copies out of VMEM
    that Mosaic otherwise starts, and waits for, at the end of the kernel.

    program(*operand_refs, *scratch_refs, *out_refs) (with `with_row`, also
    row=this rank's `layout` row) is a generator: the code
    before its first yield runs at kernel entry (start DMAs there), before the
    second right after `produce`, while the entry barrier's signals fly; each
    later step runs between the gather lanes' exchanges (yield [] after each
    step). It then yields GATHERED and is sent block(m), the [r, h] ref of
    mesh index m's gathered block, once every block has arrived; it writes
    out_refs and returns. Given `produce_and_all_gather`'s valid_rows, it
    also gets n_valid=that count (an int32 [1] ref). The gather's VMEM
    bytes are checked by `all_gather_fits` in q order (qs = range(32): no
    staging copy) with the side's as `extra_bytes`."""

    operands: tuple
    in_specs: tuple
    scratch_shapes: tuple
    out_shapes: tuple
    program: Callable
    # Pass the program this rank's `layout` row (keyword `row`), e.g. for
    # `chip_peer` / `core_of`.
    with_row: bool = False
    # The outputs' specs; None: every output in VMEM.
    out_specs: tuple | None = None


def produce_and_all_gather(
    produce,
    operands: Sequence[jax.Array],
    in_specs: Sequence,
    block_shape: Sequence[int],
    dtype,
    row: jax.Array,
    qs: Sequence[int],
    *,
    scratch_shapes: Sequence = (),
    stages=DEFAULT_STAGES,
    lanes: int = ALL_GATHER_LANES,
    collective_id: int = ALL_GATHER_COLLECTIVE_ID,
    disable_bounds_checks: bool = False,
    name: str | None = None,
    side: Side | None = None,
    valid_rows: jax.Array | None = None,
):
    """`all_gather` of a block the kernel computes itself:
    produce(*operand_refs, *scratch_refs, block) writes this rank's
    `block_shape` block of `dtype` into the [r, h] ref `block`, from the
    operands (laid out by `in_specs`) and `scratch_shapes`, while the entry
    barrier's signals are in flight. Saves the producer's own launch and its
    output's round trip. The block, with the VMEM bytes of
    `scratch_shapes` as `extra_bytes`, must pass `all_gather_fits`. With a
    `side`, returns the side's outputs (`Side`; an array when it has one),
    and the block, with the producer's and the side's VMEM bytes, must pass
    `all_gather_fits` in q order at `SIDE_VMEM_LIMIT_BYTES`. valid_rows
    (int32 [1], with a side only) is handed to the side's program."""
    if valid_rows is not None and side is None:
        raise ValueError("valid_rows is the side's: pass a side")
    perm = None if tuple(qs) == tuple(range(NUM_DEVICES)) else tuple(int(q) for q in qs)
    if side is not None and side.with_row and tuple(stages) != DEFAULT_STAGES:
        # chip_peer / core_of read the row as DEFAULT_STAGES lays it out.
        raise ValueError("a Side that takes the row needs the default stages")
    block_shape = tuple(block_shape)
    if block_shape[1] % (lanes * 128):
        lanes = 1
    scratch = [_semaphores(stages, lanes), _semaphores(stages, lanes)]
    if perm is not None or side is not None:
        scratch.append(pltpu.VMEM((NUM_DEVICES, *block_shape), dtype))
    out_shape = jax.ShapeDtypeStruct((NUM_DEVICES, *block_shape), dtype)
    out_specs = pl.BlockSpec(memory_space=pltpu.VMEM)
    side_operands, side_specs = (), ()
    if side is not None:
        side_operands, side_specs = tuple(side.operands), tuple(side.in_specs)
        out_shape = tuple(side.out_shapes)
        out_specs = side.out_specs or (out_specs,) * len(out_shape)
        if len(out_shape) == 1:
            out_shape, out_specs = out_shape[0], out_specs[0]
        scratch_shapes = (*scratch_shapes, *side.scratch_shapes)
    return pl.pallas_call(
        functools.partial(
            _all_gather_kernel,
            produce,
            len(operands),
            stages=tuple(stages),
            perm=perm,
            lanes=lanes,
            side=side,
            valid=valid_rows is not None,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 if valid_rows is None else 2,
            in_specs=[*in_specs, *side_specs],
            out_specs=out_specs,
            scratch_shapes=scratch + list(scratch_shapes),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            skip_device_barrier=True,
            disable_semaphore_checks=_DISABLE_SEMAPHORE_CHECKS,
            vmem_limit_bytes=(
                SIDE_VMEM_LIMIT_BYTES if side is not None else _VMEM_LIMIT_BYTES
            ),
            disable_bounds_checks=disable_bounds_checks,
        ),
        name=name or f"staged_all_gather-r_{block_shape[0]}-h_{block_shape[1]}",
    )(row, *(() if valid_rows is None else (valid_rows,)), *operands, *side_operands)


def _scatter_slots(stages, width):
    """Reduce-scatter receive slots: {(stage, peer): column offset}, the slot
    width of each stage and the total width. Stages run in reverse."""
    offsets, widths, total, held = {}, {}, 0, NUM_DEVICES
    for s, stage in enumerate(reversed(stages)):
        g = _size(stage)
        held //= g
        for k in range(g - 1):
            offsets[(s, k)] = total
            total += held * width
        widths[s] = held * width
    return offsets, widths, total


@dataclasses.dataclass(frozen=True)
class Epilogue:
    """Work an `all_reduce` kernel runs on the summed rows, in VMEM, after
    its exchange; its outputs are the kernel's. `operands` (laid out by
    `in_specs`) and VMEM/semaphore `scratch_shapes` are its own; `out_shapes`
    and `out_specs` the kernel's outputs. With an epilogue the kernel reads
    the partial from HBM itself (its DMA rides the entry barrier) and sums
    it in a VMEM scratch, `summed`.

    program(*operand_refs, *scratch_refs, *out_refs, summed) is a generator:
    the code before its first yield runs at kernel entry, beside the exchange
    (start DMAs there: the exchange moves VMEM blocks only, so HBM is idle);
    the rest runs once every lane has its sum in `summed`, which it may
    overwrite unless it says `reads_sum_only`, and returns. It resumes with
    the count of leading rows in the lanes that hold valid rows
    (`all_reduce`'s valid_rows; None without), the other rows' sums being
    zero. Outputs in HBM (`pltpu.HBM` shapes, `pl.ANY`
    specs) written by the program's own DMAs spare XLA's serial copies out of
    VMEM after the kernel."""

    operands: tuple
    in_specs: tuple
    scratch_shapes: tuple
    out_shapes: tuple
    out_specs: tuple
    program: Callable
    vmem_limit_bytes: int
    # The program only reads `summed`: it then runs before the kernel waits
    # for its sends to complete (the sends read `summed`), not after.
    reads_sum_only: bool = False


def _all_reduce_kernel(row, *refs, width, stages, lanes, valid, epilogue=None):
    if valid:
        n_valid, x_ref, *refs = refs
    else:
        n_valid, (x_ref, *refs) = None, refs
    prog = x_copy = None
    if epilogue is None:
        o_ref, rcv, rs_send, rs_recv, ag_send, ag_recv = refs
    else:
        n_in, n_out = len(epilogue.operands), len(epilogue.out_shapes)
        ep_in, ep_out = refs[:n_in], refs[n_in : n_in + n_out]
        rest = refs[n_in + n_out :]
        rcv, rs_send, rs_recv, ag_send, ag_recv, o_ref, x_sem, *ep_scratch = rest
        prog = epilogue.program(*ep_in, *ep_scratch, *ep_out, o_ref)
        x_copy = pltpu.make_async_copy(x_ref, o_ref, x_sem.at[0])
        x_copy.start()
    _, npeer = _stage_layout(stages)
    barrier = _signal_peers(row, npeer)
    if prog is not None:
        next(prog)  # the epilogue's DMAs, under the exchange
        x_copy.wait()
    else:
        o_ref[...] = x_ref[...]
    pl.semaphore_wait(barrier, npeer)
    r = o_ref.shape[0] // lanes
    # Lanes holding valid rows; the others skip the exchange, their sum zero.
    live = [None] * lanes
    live_rows = None
    if n_valid is not None:
        active = jnp.clip((n_valid[0] + r - 1) // r, 1, lanes)
        live_rows = active * r
        live = [None] + [i < active for i in range(1, lanes)]
        for i in range(1, lanes):

            @pl.when(jnp.logical_not(live[i]))
            def _(i=i):
                o_ref[pl.ds(i * r, r), :] = jnp.zeros((r, o_ref.shape[1]), o_ref.dtype)

    def lane(i):
        rows = pl.ds(i * r, r)
        return _all_reduce_lane(
            row,
            o_ref.at[rows],
            rcv.at[rows],
            (rs_send.at[i], rs_recv.at[i], ag_send.at[i], ag_recv.at[i]),
            width=width,
            stages=stages,
            live=live[i],
        )

    lane_sends = _interleave(lane(i) for i in range(lanes))

    def run_epilogue():
        try:
            prog.send(live_rows)
        except StopIteration:
            pass
        else:
            raise RuntimeError("an Epilogue program yields once")

    # Every lane has waited its last receives once _interleave returns, so
    # `summed` is final; its sends may still be reading it.
    if prog is not None and epilogue.reads_sum_only:
        run_epilogue()
    for i, sends in enumerate(lane_sends):

        def wait_sends(sends=sends):
            for copy in sends:
                copy.wait_send()

        _when(live[i], wait_sends)
    if prog is not None and not epilogue.reads_sum_only:
        run_epilogue()


def _all_reduce_lane(row, out, rcv, sems, *, width, stages, live=None):
    """Lane program of the all-reduce of the rows out (rcv: those rows of
    the receive slots); with `live`, it moves and sums only where that holds
    (`_gather_stages`)."""
    rs_send, rs_recv, ag_send, ag_recv = sems
    q = row[0]
    lay, npeer = _stage_layout(stages)
    offsets, widths, _ = _scatter_slots(stages, width)

    def cols(lo, n):
        return out.at[:, pl.ds(pl.multiple_of(lo * width, width), n * width)]

    held = NUM_DEVICES
    for s, (g, col) in enumerate(reversed(lay)):
        held //= g
        slots = [rcv.at[:, pl.ds(offsets[(s, k)], widths[s])] for k in range(g - 1)]
        copies = _started(
            (
                pltpu.make_async_remote_copy(
                    cols((row[npeer + col + k] // held) * held, held),
                    slots[k],
                    rs_send.at[s, k],
                    rs_recv.at[s, k],
                    device_id=(row[col + k],),
                    device_id_type=_MESH,
                )
                for k in range(g - 1)
            ),
            live,
        )
        yield copies
        mine = cols((q // held) * held, held)

        def receive_and_sum(s=s, slots=slots, mine=mine):
            for k, slot in enumerate(slots):
                pltpu.make_async_copy(slot, slot, rs_recv.at[s, k]).wait()
            _sum_into(mine, [mine, *slots])

        _when(live, receive_and_sum)
    yield from _gather_stages(row, cols, stages, ag_send, ag_recv, live)


def _sum_into(dst, parts):
    """dst = the f32 sum of parts in list order, rounded to dst's dtype, a
    strip of rows at a time so the sum stays in registers."""
    r = dst.shape[0]
    strip = 16 if r % 16 == 0 else r

    def add_strip(i, carry):
        rows = pl.ds(pl.multiple_of(i * strip, strip), strip)
        acc = parts[0][rows, :].astype(jnp.float32)
        for part in parts[1:]:
            acc += part[rows, :].astype(jnp.float32)
        dst[rows, :] = acc.astype(dst.dtype)
        return carry

    jax.lax.fori_loop(0, r // strip, add_strip, 0)


def all_reduce_fits(shape: Sequence[int], dtype) -> bool:
    """Whether `all_reduce` takes an [r, h] partial of `dtype`: bf16, h in 32
    lane-aligned column blocks, and the result and the receive slots within
    the VMEM limit."""
    r, h = shape
    if np.dtype(dtype) != jnp.bfloat16 or h % (NUM_DEVICES * 128):
        return False
    _, _, slots = _scatter_slots(DEFAULT_STAGES, h // NUM_DEVICES)
    need = _padded_block_bytes((r, 2 * h + slots), dtype)
    return need <= _VMEM_LIMIT_BYTES - _VMEM_SLACK_BYTES


def all_reduce_slot_bytes(shape: Sequence[int], dtype) -> int:
    """VMEM bytes of `all_reduce`'s receive slots for an [r, h] partial."""
    _, _, slots = _scatter_slots(DEFAULT_STAGES, shape[1] // NUM_DEVICES)
    return _padded_block_bytes((shape[0], slots), dtype)


def all_reduce(
    x: jax.Array,
    row: jax.Array,
    *,
    stages=DEFAULT_STAGES,
    lane_rows: int = ALL_REDUCE_LANE_ROWS,
    collective_id: int = ALL_REDUCE_COLLECTIVE_ID,
    epilogue: Epilogue | None = None,
    name: str | None = None,
    valid_rows: jax.Array | None = None,
):
    """The sum of this rank's x ([r, h]) over the 32 ranks of the mesh axis,
    on every rank. Call inside shard_map over that axis; row: this rank's
    int32 row of `layout(coords, stages)`. x must pass `all_reduce_fits`.
    The rows run in interleaved pipelines of `lane_rows` rows, a multiple of
    16 (bf16 row tiles); one when r does not split into them. With an
    `epilogue`, returns its outputs (`Epilogue`). valid_rows (int32 [1], the
    same on every rank) says rows [0, n) carry tokens: only the lanes that
    hold them are exchanged and summed, the other lanes' sums are zero."""
    width = x.shape[1] // NUM_DEVICES
    _, _, slots = _scatter_slots(stages, width)
    r = x.shape[0]
    ok = lane_rows > 0 and lane_rows % 16 == 0 and r % lane_rows == 0
    lanes = r // lane_rows if ok else 1
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    in_specs, operands = [vmem], (x,)
    out_shape, out_specs = jax.ShapeDtypeStruct(x.shape, x.dtype), vmem
    scratch = [pltpu.VMEM((x.shape[0], slots), x.dtype)] + [
        _semaphores(stages, lanes)
    ] * 4
    vmem_limit = _VMEM_LIMIT_BYTES
    if epilogue is not None:
        # In HBM: an XLA copy into VMEM would run before the kernel, unhidden.
        operands = (pltpu.with_memory_space_constraint(x, pltpu.HBM),)
        in_specs = [pl.BlockSpec(memory_space=pl.ANY), *epilogue.in_specs]
        operands += tuple(epilogue.operands)
        out_shape, out_specs = tuple(epilogue.out_shapes), tuple(epilogue.out_specs)
        scratch += [
            pltpu.VMEM(x.shape, x.dtype),  # the sum
            pltpu.SemaphoreType.DMA((1,)),  # the partial's copy into it
            *epilogue.scratch_shapes,
        ]
        vmem_limit = epilogue.vmem_limit_bytes
    return pl.pallas_call(
        functools.partial(
            _all_reduce_kernel,
            width=width,
            stages=tuple(stages),
            lanes=lanes,
            valid=valid_rows is not None,
            epilogue=epilogue,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 if valid_rows is None else 2,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            skip_device_barrier=True,
            disable_semaphore_checks=_DISABLE_SEMAPHORE_CHECKS,
            vmem_limit_bytes=vmem_limit,
        ),
        name=name or f"staged_all_reduce-r_{x.shape[0]}-h_{x.shape[1]}",
    )(row, *(() if valid_rows is None else (valid_rows,)), *operands)
