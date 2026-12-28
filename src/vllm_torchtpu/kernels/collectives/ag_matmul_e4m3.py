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
"""Row all-gather of e4m3 activations fused with the e4m3 x e4m3 matmul that
consumes them, over the 8 TensorCores of a tpu7x 2x2x1.

Every rank holds its row shard q [R, K] (e4m3, rank r owns rows
[r R, (r + 1) R) of the step) and the gathered per-row f32 scales [8 R, 1]
(or `tp_all_reduce.all_gather_small_view`'s lane-dense view of them);
the result is ``bf16(dot(gather(q), w) * scale * w_scale)`` [8 R, N] with the
rank's own weight block w [K, N]: the matmul of a sequence-parallel step's
all-gathered activations, without waiting for the whole gather.

Transfers (one fused Pallas call; each received row block gets its own place
in the gathered buffer, so no credits are needed):

1. ICI ring per core index: the cores with the same core index on the 4 chips
   form a ring (x, y, x, y links). The top half of each shard's rows travels
   clockwise and the bottom half counter-clockwise, 3 hops each, so both of
   a chip's links carry traffic in both directions every step.
2. d2d: each core sends its own shard to its sibling at the start and
   forwards every ring half to the sibling as it lands.

Every half shard travels as a few row chunks, each with its own semaphores,
and a chunk is forwarded and multiplied (the weight held in VMEM) as soon as
it lands, so only the last chunks' products run after the last transfer.
At T = 8192 (1024 rows x 6144 per rank, N = 1536) the call takes about as
long as the transfers alone (8 TensorCores of a tpu7x 2x2x1), its
TensorCore mostly idle: an ``epilogue`` runs the consumer's row-wise work on
each chunk's output there (`ag_matmul`).
"""

import functools
import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import qar_all_reduce as qar
from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs

BF16, F32, E4M3 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
# Same communication pattern (barrier over all 8 cores, sibling + ring
# neighbours) as qar_reduce_scatter.
COLLECTIVE_ID = qar.COLLECTIVE_ID
SIB, CW_NEXT, CW_PREV, POS, CORE, OWNER = (
    qrs.SIB,
    qrs.CW_NEXT,
    qrs.CW_PREV,
    qrs.POS,
    qrs.CORE,
    qrs.OWNER,
)
_MESH = pl.DeviceIdType.MESH
_N = 8
# e4m3 sublane tile: a half shard keeps whole (32, 128) tiles.
ROW_ALIGN = 64
# Row chunks a matmul pass copies to VMEM before it multiplies the first.
_BUFS = 4
# Of a tpu7x TensorCore's 64 MiB.
_MAX_VMEM = 48 << 20


def layout_table(devices: Sequence) -> np.ndarray:
    """int32 [6, 8] over the mesh order (qar_reduce_scatter.layout_table)."""
    return qrs.layout_table(devices)


def applies(rows: int, k: int, n: int) -> bool:
    """Whether the fused call takes a shard of ``rows`` rows (else the caller
    gathers and multiplies with XLA): whole tiles, and its VMEM within
    _MAX_VMEM."""
    if rows % ROW_ALIGN or k % 128 or n % 128:
        return False
    half = rows // 2
    return _vmem_limit(rows, k, n, half // chunks(half)) <= _MAX_VMEM


def takes_scale_view(rows: int, n_chunks: int = 4) -> bool:
    """Whether a shard of ``rows`` rows (``n_chunks``: `ag_matmul`'s tuning)
    can take its gathered scales as `tp_all_reduce.all_gather_small_view`'s
    [8 m, 128] view: every row chunk's scales sit in one 128-lane row."""
    half = rows // 2
    return 128 % (half // chunks(half, n_chunks)) == 0


def _vmem_limit(r: int, k: int, n: int, ch: int, extra: int = 0) -> int:
    """The weight, the row-chunk and out buffers, the gathered scales (one
    lane-padded f32 row each), the column scales and ``extra`` bytes (an
    epilogue's operands), with a margin."""
    need = k * n + _BUFS * ch * k + 2 * ch * n * 2 + _N * r * 128 * 4 + 8 * n * 4
    return max(32 << 20, -(-int((need + extra) * 1.25) // (1 << 20)) << 20)


def _vmem_bytes(shape: tuple[int, ...], dtype) -> int:
    """Bytes of a VMEM buffer of ``shape``, its minor dim padded to 128 lanes."""
    *major, minor = shape
    return math.prod(major) * -(-minor // 128) * 128 * jnp.dtype(dtype).itemsize


def chunks(half: int, want: int = 4) -> int:
    """Chunks per half shard: at most ``want``, in whole e4m3 (32, 128) tiles,
    each of at least 128 rows (64 for halves under 256 rows), else one."""
    min_rows = 128 if half >= 256 else 64
    for c in range(want, 1, -1):
        if half % (c * 32) == 0 and half // c >= min_rows:
            return c
    return 1


def _select(values, i):
    """``values[i]`` for static ints and a scalar index: a select chain."""
    v = jnp.int32(values[-1])
    for x in range(len(values) - 2, -1, -1):
        v = jnp.where(i == x, jnp.int32(values[x]), v)
    return v


@functools.cache
def _fused_call(
    r: int,
    k: int,
    widths: tuple[int, ...],
    table: tuple[int, ...],
    interpret=None,
    compute: bool = True,
    comm: bool = True,
    n_chunks: int = 4,
    tn: int = 512,
    view_rows: int | None = None,
    epilogue=None,
    row_specs: tuple[tuple[int, object], ...] = (),
    const_specs: tuple[tuple[tuple[int, ...], object], ...] = (),
):
    """(rank [1], q [r, k] e4m3, scale [8 r, 1] f32 (with ``view_rows`` m:
    the [8 m, 128] view, rank j's scales flat from row j m), w [k, n] e4m3,
    w_scale [1, n] f32) -> (one bf16 [8 r, width] per column group of
    ``widths``, which split n in order; the gathered rows). ``table``: the
    flattened `layout_table` [6, 8], compiled in (no table operand to copy
    into SMEM at entry): this rank's entries as select chains on the mesh
    index, the OWNER row (the same for every rank) into an SMEM scratch.

    Every half shard travels as ``n_chunks`` row chunks with their own
    semaphores; a chunk is forwarded and multiplied as soon as it lands, so
    only the last chunks' products run after the last transfer.

    ``epilogue`` (`ag_matmul`): its row operands ([8 r, width] in HBM, one
    per ``row_specs`` (width, dtype)) and constants (VMEM, ``const_specs``
    (shape, dtype)) follow ``w_scale``."""
    n = sum(widths)
    h2 = r // 2
    nc = chunks(h2, n_chunks)
    ch = h2 // nc  # rows per chunk = rows per matmul unit
    tn = math.gcd(n, tn)
    if view_rows is not None and 128 % ch:
        raise ValueError(f"{ch}-row chunks straddle the scale view's rows")
    if tn % 128:
        raise ValueError(f"{n} columns are not a multiple of 128")
    groups = len(widths)
    col0 = np.cumsum((0,) + widths)[:-1].tolist()

    tab = np.asarray(table, np.int32).reshape(-1, _N)
    n_rows, n_consts = len(row_specs), len(const_specs)

    def kernel(rank_ref, q_ref, s_ref, w_hbm, ws_ref, *refs):
        row_hbm, refs = refs[:n_rows], refs[n_rows:]
        consts, refs = refs[:n_consts], refs[n_consts:]
        outs = refs[:groups]
        (
            xg,
            w_vmem,
            xbuf,
            obuf,
            w_sem,
            x_sem,
            o_sem,
            ring_send,
            ring_recv,
            sib_send,
            sib_recv,
            count,
            owners,
        ) = refs[groups : groups + 13]
        row_bufs = refs[groups + 13 : groups + 13 + n_rows]
        row_sems = refs[groups + 13 + n_rows :]
        me = rank_ref[0]
        core, pos, sib, nxt, prv = (
            _select(tab[row], me) for row in (CORE, POS, SIB, CW_NEXT, CW_PREV)
        )
        for i in range(_N):
            owners[i] = jnp.int32(tab[OWNER, i])

        w_copy = pltpu.make_async_copy(w_hbm, w_vmem, w_sem)
        w_copy.start()
        count[0] = 0

        barrier = pltpu.get_barrier_semaphore()
        for dv in range(_N):
            pl.semaphore_signal(barrier, 1, device_id=(dv,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, _N)

        def owner(p, c):
            return owners[lax.rem(p + 8, 4) * 2 + c]

        def row0(block, half, c):
            return pl.multiple_of(block * r + half * h2 + c * ch, 32)

        def chunk(ref, block, half, c):
            return ref.at[pl.ds(row0(block, half, c), ch)]

        def remote(src, dst, ssem, rsem, dev):
            return pltpu.make_async_remote_copy(
                src, dst, ssem, rsem, device_id=(dev,), device_id_type=_MESH
            )

        def ring_block(step, d, c_idx):
            """Block whose half d reaches core index c_idx at ring step
            ``step``: clockwise (d 0) from pos - 1 - step, counter-clockwise
            (d 1) from pos + 1 + step."""
            return owner(pos + (2 * d - 1) * (1 + step), c_idx)

        def slot(step, d, c):
            return (2 * step + d) * nc + c

        def send(block, d, c, step, dev, sems, src=None):
            """Start the copy of chunk c of half d of ``block`` (read from xg,
            or from ``src``'s rows of that chunk) to ``dev``, received there as
            (step, d, c) on ``sems`` (send, recv)."""
            if comm:
                ref = chunk(xg, block, d, c)
                if src is not None:
                    src = src.at[pl.ds(pl.multiple_of(d * h2 + c * ch, 32), ch)]
                remote(
                    ref if src is None else src,
                    ref,
                    sems[0].at[slot(step, d, c)],
                    sems[1].at[slot(step, d, c)],
                    dev,
                ).start()

        def wait_recv(block, d, c, step, sems):
            if comm:
                ref = chunk(xg, block, d, c)
                remote(
                    ref,
                    ref,
                    sems[0].at[slot(step, d, c)],
                    sems[1].at[slot(step, d, c)],
                    me,
                ).wait_recv()

        def out_copy(b, g, row):
            return pltpu.make_async_copy(
                obuf.at[b, :, pl.ds(col0[g], widths[g])],
                outs[g].at[pl.ds(row, ch)],
                o_sem.at[b, g],
            )

        def chunk_scales(dst, block, local):
            """[ch, 1] f32 scales of out rows [dst, dst + ch): rows [local,
            local + ch) of ``block``'s shard. From the view, the chunk's lanes
            of one row are moved to sublanes by a one-hot select and lane sum
            (one nonzero term: the same f32 values)."""
            if view_rows is None:
                return s_ref[pl.ds(dst, ch), :]
            flat = block * (view_rows * 128) + local
            row = s_ref[pl.ds(flat // 128, 1), :]
            lane = lax.rem(flat, 128)
            shape = (ch, 128)
            pick = lax.broadcasted_iota(jnp.int32, shape, 1) == (
                lax.broadcasted_iota(jnp.int32, shape, 0) + lane
            )
            return jnp.sum(
                jnp.where(pick, jnp.broadcast_to(row, shape), 0.0),
                axis=1,
                keepdims=True,
            )

        def row_copies(u, dst):
            """Copies of out rows [dst, dst + ch) of every epilogue row operand
            into its buffer slot u."""
            return [
                pltpu.make_async_copy(hbm.at[pl.ds(dst, ch)], buf.at[u], sem.at[u])
                for hbm, buf, sem in zip(row_hbm, row_bufs, row_sems)
            ]

        def run_units(units):
            """Out rows [dst, dst + ch) from src rows [row, row + ch) for each
            (src, row, dst, block, local) of ``units`` (all landed; ``block``,
            ``local``: the rows' owner and their row in its shard): every
            unit's rows (and its epilogue rows) are copied to VMEM first, then
            each is multiplied as its copy lands, its epilogue run, and its
            out copies are started once the previous unit's are waited."""
            if not compute:
                return
            copies = []
            for u, (src, row, dst, *_) in enumerate(units):
                cp = pltpu.make_async_copy(
                    src.at[pl.ds(row, ch)], xbuf.at[u], x_sem.at[u]
                )
                cp.start()
                rcps = row_copies(u, dst)
                for rcp in rcps:
                    rcp.start()
                copies.append((cp, rcps))
            for u, ((cp, rcps), (_, _, dst, block, local)) in enumerate(
                zip(copies, units)
            ):
                cp.wait()
                i = count[0]
                b = lax.rem(i, 2)
                s_t = chunk_scales(dst, block, local)
                for j in range(n // tn):
                    acc = jnp.dot(
                        xbuf[u],
                        w_vmem[:, j * tn : (j + 1) * tn],
                        preferred_element_type=F32,
                    )
                    acc = acc * s_t * ws_ref[:, j * tn : (j + 1) * tn]
                    obuf[b, :, j * tn : (j + 1) * tn] = acc.astype(BF16)
                if epilogue is not None:
                    for rcp in rcps:
                        rcp.wait()
                    epilogue(obuf.at[b], tuple(buf.at[u] for buf in row_bufs), consts)

                @pl.when(i > 0)
                def _(b=b, dst=dst):
                    for g in range(groups):
                        out_copy(1 - b, g, dst).wait()

                for g in range(groups):
                    out_copy(b, g, dst).start()
                count[0] = i + 1

        def unit(block, d, c):
            row = row0(block, d, c)
            return xg, row, row, block, d * h2 + c * ch

        ring = (ring_send, ring_recv)
        sibs = (sib_send, sib_recv)
        # Own shard: chunks of the top half clockwise, of the bottom half
        # counter-clockwise, both halves to the sibling. Its rows are not
        # copied into xg (a local HBM copy of the shard measured ~180 us).
        for c in range(nc):
            send(me, 0, c, 0, nxt, ring, src=q_ref)
            send(me, 1, c, 0, prv, ring, src=q_ref)
        for c in range(nc):
            for d in range(2):
                send(me, d, c, 0, sib, sibs, src=q_ref)

        w_copy.wait()

        def own_unit(u):
            """Chunk u of the own shard (half u // nc, chunk u % nc)."""
            row = pl.multiple_of(u * ch, 32)
            return q_ref, row, pl.multiple_of(me * r + row, 32), me, row

        # Whole passes of _BUFS own chunks run as one loop body: a smaller
        # program (R 1024: 37.9K -> 27.2K bundles), the same products.
        passes = 2 * nc // _BUFS

        def own_pass(p, carry):
            run_units([own_unit(p * _BUFS + i) for i in range(_BUFS)])
            return carry

        lax.fori_loop(0, passes, own_pass, 0)
        rest = range(passes * _BUFS, 2 * nc)
        if rest:
            run_units([own_unit(u) for u in rest])

        def sib_units(step, c):
            """Wait for and multiply the sibling's chunk c of ring step
            ``step`` (its own shard at step 0, else its forward of its
            ring step - 1)."""
            units = []
            for d in range(2):
                if isinstance(step, int):
                    blk = sib if step == 0 else ring_block(step - 1, d, 1 - core)
                else:
                    blk = jnp.where(step == 0, sib, ring_block(step - 1, d, 1 - core))
                wait_recv(blk, d, c, step, sibs)
                units.append(unit(blk, d, c))
            run_units(units)

        def step_body(step, carry):
            def chunk_body(c, carry):
                # The sibling's chunk landed during the previous step (or at
                # the start): multiply it while this step's chunk crosses.
                sib_units(step, c)
                units = []
                for d in range(2):
                    blk = ring_block(step, d, core)
                    wait_recv(blk, d, c, step, ring)
                    dev = nxt if d == 0 else prv

                    @pl.when(step < 2)
                    def _(blk=blk, d=d, dev=dev):
                        send(blk, d, c, step + 1, dev, ring)

                    send(blk, d, c, step + 1, sib, sibs)
                    units.append(unit(blk, d, c))
                run_units(units)

                # Last step: the sibling forwards its chunk as it lands.
                @pl.when(step == 2)
                def _():
                    sib_units(3, c)

                return carry

            return lax.fori_loop(0, nc, chunk_body, carry)

        lax.fori_loop(0, 3, step_body, 0)

        if comm:
            # Every send: the own shard's to the ring and the sibling, the ring
            # forwards of steps 0-1, the sibling forwards of steps 0-2.
            ref = chunk(xg, me, 0, 0)
            for first, sems, sends in (
                (slot(0, 0, 0), ring, 6 * nc),
                (slot(0, 0, 0), sibs, 8 * nc),
            ):
                for i in range(first, first + sends):
                    remote(ref, ref, sems[0].at[i], sems[1].at[i], me).wait_send()
        if compute:
            last = lax.rem(count[0] - 1, 2)
            for g in range(groups):
                out_copy(last, g, 0).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    row_scratch = [pltpu.VMEM((_BUFS, ch, width), dt) for width, dt in row_specs]
    row_scratch += [pltpu.SemaphoreType.DMA((_BUFS,)) for _ in row_specs]
    extra = sum(_vmem_bytes((_BUFS, ch, width), dt) for width, dt in row_specs)
    extra += sum(_vmem_bytes(shape, dt) for shape, dt in const_specs)
    out_shape = tuple(
        jax.ShapeDtypeStruct((_N * r, width), BF16) for width in widths
    ) + (
        jax.ShapeDtypeStruct((_N * r, k), E4M3),  # xg: the gathered rows
    )
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, vmem, hbm, vmem] + [hbm] * n_rows + [vmem] * n_consts,
            out_specs=[hbm] * (groups + 1),
            scratch_shapes=[
                pltpu.VMEM((k, n), E4M3),
                pltpu.VMEM((_BUFS, ch, k), E4M3),
                pltpu.VMEM((2, ch, n), BF16),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((_BUFS,)),
                pltpu.SemaphoreType.DMA((2, groups)),
                pltpu.SemaphoreType.DMA((6 * nc,)),
                pltpu.SemaphoreType.DMA((6 * nc,)),
                pltpu.SemaphoreType.DMA((8 * nc,)),
                pltpu.SemaphoreType.DMA((8 * nc,)),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SMEM((_N,), jnp.int32),  # the OWNER row
            ]
            + row_scratch,
        ),
        # Every DMA is waited before the kernel ends (the sends at the end,
        # each receive before its chunk is read, the out copies by count) and
        # every peer and row offset comes from the validated table: no Mosaic
        # bounds or exit-semaphore checks.
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=_vmem_limit(r, k, n, ch, extra),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        name=f"ag_matmul_e4m3-r_{r}-k_{k}-n_{n}",
        **kw,
    )


def ag_matmul(
    q: jax.Array,
    scale: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    me: jax.Array,
    tab: np.ndarray,
    interpret=None,
    compute: bool = True,
    comm: bool = True,
    widths: tuple[int, ...] | None = None,
    epilogue=None,
    row_operands: Sequence[jax.Array] = (),
    constants: Sequence[jax.Array] = (),
    **tuning,
) -> jax.Array | tuple[jax.Array, ...]:
    """Fused call (TPU; ``interpret`` for CPU tests): q [R, K] e4m3 (this
    rank's rows), scale [8 R, 1] f32 (all rows, rank order) or, when
    `takes_scale_view`, the [8 m, 128] `tp_all_reduce.all_gather_small_view`
    of the ranks' [R, 1] scales, w [K, N] e4m3,
    w_scale [N] -> bf16 [8 R, N]; with ``widths`` (column groups splitting N
    in order, each a multiple of 128) one bf16 [8 R, width] per group. Call
    under shard_map over the 1-D mesh whose order ``tab`` describes.

    ``epilogue`` (hashable: it keys the compiled call) runs on every row
    chunk's bf16 output before it is copied out, as
    ``epilogue(out_ref, row_refs, const_refs)``: ``out_ref`` [rows, N] in
    VMEM, rewritten in place; ``row_refs`` the same out rows of each of
    ``row_operands`` ([8 R, width] each, copied in with the chunk);
    ``const_refs`` ``constants`` in VMEM."""
    r, k = q.shape
    n = w.shape[1]
    if not applies(r, k, n):
        raise ValueError(f"ag_matmul_e4m3: shard [{r}, {k}] x [{k}, {n}] not tiled")
    groups = (n,) if widths is None else tuple(widths)
    if any(width % 128 for width in groups):
        raise ValueError(f"ag_matmul_e4m3: column groups {groups} not multiples of 128")
    if sum(groups) != n:
        raise ValueError(f"ag_matmul_e4m3: column groups {groups} do not split {n}")
    if scale.shape == (_N * r, 1):
        view_rows = None
    elif scale.shape[1:] == (128,) and scale.shape[0] % _N == 0:
        view_rows = scale.shape[0] // _N
        if view_rows * 128 < r or not takes_scale_view(r, tuning.get("n_chunks", 4)):
            raise ValueError(f"ag_matmul_e4m3: scale view {scale.shape} for {r} rows")
    else:
        raise ValueError(f"ag_matmul_e4m3: scales {scale.shape} for {r} rows")
    rank = me.reshape(1).astype(jnp.int32)
    ws = w_scale.reshape(1, n).astype(F32)
    table = tuple(int(v) for v in np.asarray(tab).ravel())
    if any(x.shape[0] != _N * r for x in row_operands):
        raise ValueError(f"ag_matmul_e4m3: row operands not of {_N * r} rows")
    if (row_operands or constants) and epilogue is None:
        raise ValueError("ag_matmul_e4m3: epilogue operands without an epilogue")
    call = _fused_call(
        r,
        k,
        groups,
        table,
        interpret,
        compute,
        comm,
        view_rows=view_rows,
        epilogue=epilogue,
        row_specs=tuple((x.shape[1], x.dtype) for x in row_operands),
        const_specs=tuple((tuple(x.shape), x.dtype) for x in constants),
        **tuning,
    )
    outs = call(rank, q, scale.astype(F32), w, ws, *row_operands, *constants)[:-1]
    return outs[0] if widths is None else tuple(outs)


def ag_matmul_ref(
    q: jax.Array, scale: jax.Array, w: jax.Array, w_scale: jax.Array, axis: str
) -> jax.Array:
    """XLA reference under the same shard_map: all-gather, then the dot of
    quant._e4m3_rows_matmul."""
    qg = lax.all_gather(q, axis, tiled=True)
    acc = lax.dot(qg, w, preferred_element_type=F32)
    return (acc * scale.astype(F32) * w_scale.reshape(1, -1).astype(F32)).astype(BF16)
