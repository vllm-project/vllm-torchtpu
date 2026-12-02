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
"""All-gather of a [r, ...] array of any dtype over the 16 cores of a 2x2x2
slice of 2-core chips, as rotated halving-doubling by remote DMAs.

The schedule is rotated_collectives.all_gather's: three chip phases, each
sending every block held so far to the axis neighbour, each block forwarded to
the chip-mate as it lands, and three parts at once, each taking the chip axes
in another order. Here the parts split each core's block along its leading row
dimension instead of its columns, so the trailing dimensions may have any shape
and tiling: the sequence-parallel prefill gathers the fp8 MoE input rows
x_q [r, h/128, 128] with it (TPU_MOE_PREFILL_ROTATED_COLLECTIVES).

Row block m of the [16 r, ...] output is the rows of the core at mesh index m,
bitwise ``lax.all_gather(x, axis, axis=0, tiled=True)``. The peers come from
``rotated_collectives.peer_table(places, "all_gather")``.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental import rotated_collectives as rc

# Barrier semaphore group; the other collective kernels use 0, 5, 7, 9, 11, 13
# and 15.
COLLECTIVE_ID = 17
PARTS = len(rc.ROTATIONS)


def row_align(shape, dtype):
    """Rows each part holds a multiple of: 1 when the rows are an untiled
    leading dimension (3 or more dims), else one sublane tile of `dtype`."""
    if len(shape) >= 3:
        return 1
    return 8 * max(1, 4 // jnp.dtype(dtype).itemsize)


def part_rows(rows, align=1, parts=PARTS):
    """Row counts of the parts of a `rows`-row block: multiples of `align`, as
    even as they go (e.g. 86, 85, 85 of 256)."""
    units = rows // align
    return [align * (units // parts + (j < units % parts)) for j in range(parts)]


def supports(shape, dtype, cores=rc.CORES):
    """Whether all_gather takes a per-core block of `shape` and `dtype`: at
    least two dims and every part a non-empty whole number of row tiles."""
    if len(shape) < 2 or cores not in rc.SUPPORTED_CORES:
        return False
    parts = rc.spec_for(cores).nsub
    align = row_align(shape, dtype)
    return shape[0] % align == 0 and shape[0] >= parts * align


_ROW_AG_VMEM_MAX = 48 << 20


def all_gather(
    x, rank, table, *, axis, dict_ids=True, vmem=False, interpret=None, name=None
):
    """x [r, ...] (this core's rows) -> [cores * r, ...] of x's dtype, row
    block m the rows of mesh index m. rank int32 [1] (this core's mesh index),
    table int32 [cores * TABLE_WIDTH] (rotated_collectives.peer_table "all_gather")."""
    spec = rc.spec_for_table(table)
    cores, chips, phases, parts, ag_blocks = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.ag_blocks,
    )
    r = x.shape[0]
    if not supports(x.shape, x.dtype, cores=cores):
        raise ValueError(
            f"row all_gather ({cores} cores) does not take {x.dtype} {x.shape}"
        )
    counts = part_rows(r, row_align(x.shape, x.dtype), parts=parts)
    starts = [sum(counts[:j]) for j in range(parts)]
    trail = 1
    for dim in x.shape[1:]:
        trail *= dim
    out_bytes = cores * r * trail * jnp.dtype(x.dtype).itemsize
    use_vmem = bool(vmem) and (out_bytes <= _ROW_AG_VMEM_MAX)

    def blk(ref, block, j):
        return ref.at[pl.ds(block * r + starts[j], counts[j])]

    if use_vmem:
        def vmem_kernel(
            rank_ref, t_ref, x_ref, o_ref, o_buf, lsem, send, recv, msend, mrecv
        ):
            me = rank_ref[0]
            base = me * rc.TABLE_WIDTH

            def at(column):
                return t_ref[base + column]

            mate = at(spec.mate)
            mate_base = mate * rc.TABLE_WIDTH

            def mate_at(column):
                return t_ref[mate_base + column]

            peers = [
                at(spec.partner + j * phases + k)
                for j in range(parts)
                for k in range(phases)
            ]
            bsem = pltpu.get_barrier_semaphore()
            for p in [mate] + peers[:phases]:
                pl.semaphore_signal(
                    bsem,
                    1,
                    device_id=rc._peer(p, axis, dict_ids),
                    device_id_type=rc.MESH,
                )

            local_in = pltpu.make_async_copy(
                x_ref, o_buf.at[pl.ds(me * r, r)], lsem.at[0]
            )
            local_in.start()
            pl.semaphore_wait(bsem, phases + 1)
            local_in.wait()

            def remote(src, dst, s, rv, p):
                pltpu.make_async_remote_copy(
                    src,
                    dst,
                    s,
                    rv,
                    device_id=rc._peer(p, axis, dict_ids),
                    device_id_type=rc.MESH,
                ).start()

            def drain(block, j):
                pltpu.make_async_copy(
                    blk(o_buf, block, j), blk(o_ref, block, j), lsem.at[1]
                ).start()

            for j in range(parts):
                remote(
                    blk(o_buf, me, j), blk(o_buf, me, j), msend, mrecv.at[j], mate
                )
            # Drain own block to HBM overlapped with ICI phases.
            pltpu.make_async_copy(
                o_buf.at[pl.ds(me * r, r)], o_ref.at[pl.ds(me * r, r)], lsem.at[1]
            ).start()
            for k in range(phases + 1):
                for j in range(parts):
                    if k > 0:
                        for i in range(2 ** (k - 1)):
                            n = j * ag_blocks + 2 ** (k - 1) - 1 + i
                            block = at(spec.ag_recv + n)
                            land = blk(o_buf, block, j)
                            rc._wait(land, recv.at[n])
                            remote(land, land, msend, mrecv.at[parts + n], mate)
                            drain(block, j)
                    if k < phases:
                        partner = peers[j * phases + k]
                        for i in range(2**k):
                            n = j * ag_blocks + 2**k - 1 + i
                            block = at(spec.ag_send + n)
                            src = blk(o_buf, me, j) if i == 0 else blk(o_buf, block, j)
                            remote(src, blk(o_buf, block, j), send, recv.at[n], partner)
                # While phase k ICI is in flight, drain mate blocks sent in previous phase.
                if k == 1:
                    for j in range(parts):
                        rc._wait(blk(o_buf, mate, j), mrecv.at[j])
                        drain(mate, j)
                elif k > 1:
                    for j in range(parts):
                        for i in range(2 ** (k - 2)):
                            n = j * ag_blocks + 2 ** (k - 2) - 1 + i
                            mblk = mate_at(spec.ag_recv + n)
                            rc._wait(blk(o_buf, mblk, j), mrecv.at[parts + n])
                            drain(mblk, j)
            # Drain final phase's mate blocks.
            if phases == 0:
                for j in range(parts):
                    rc._wait(blk(o_buf, mate, j), mrecv.at[j])
                    drain(mate, j)
            else:
                for j in range(parts):
                    for i in range(2 ** (phases - 1)):
                        n = j * ag_blocks + 2 ** (phases - 1) - 1 + i
                        mblk = mate_at(spec.ag_recv + n)
                        rc._wait(blk(o_buf, mblk, j), mrecv.at[parts + n])
                        drain(mblk, j)
            rc._wait(o_buf.at[pl.ds(0, ag_blocks * r)], send)
            rc._wait(o_buf.at[pl.ds(0, chips * r)], msend)
            pltpu.make_async_copy(o_buf, o_ref, lsem.at[1]).wait()

        kw = {"interpret": interpret} if interpret is not None else {}
        return pl.pallas_call(
            vmem_kernel,
            out_shape=jax.ShapeDtypeStruct((cores * r, *x.shape[1:]), x.dtype),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((cores * r, *x.shape[1:]), x.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((ag_blocks * parts,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((chips * parts,)),
            ],
            compiler_params=pltpu.CompilerParams(
                collective_id=COLLECTIVE_ID,
                vmem_limit_bytes=min(max(32 << 20, out_bytes + (8 << 20)), 64 << 20),
            ),
            name=name or f"rotated_row_all_gather_c{cores}_r{r}_vmem",
            **kw,
        )(rank.reshape(1).astype(jnp.int32), table, x)

    def kernel(rank_ref, t_ref, x_ref, o_ref, stage, lsem, send, recv, msend, mrecv):
        me = rank_ref[0]
        base = me * rc.TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        mate = at(spec.mate)
        peers = [
            at(spec.partner + j * phases + k)
            for j in range(parts)
            for k in range(phases)
        ]
        rc._barrier([mate] + peers[:phases], axis, dict_ids)

        local_in = pltpu.make_async_copy(x_ref, stage, lsem)
        local_in.start()

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src,
                dst,
                s,
                rv,
                device_id=rc._peer(p, axis, dict_ids),
                device_id_type=rc.MESH,
            ).start()

        def own(j):
            return x_ref.at[pl.ds(starts[j], counts[j])]

        for j in range(parts):
            remote(own(j), blk(o_ref, me, j), msend, mrecv, mate)
        for k in range(phases + 1):
            for j in range(parts):
                if k > 0:
                    for i in range(2 ** (k - 1)):
                        n = j * ag_blocks + 2 ** (k - 1) - 1 + i
                        block = at(spec.ag_recv + n)
                        land = blk(o_ref, block, j)
                        rc._wait(land, recv.at[n])
                        remote(land, land, msend, mrecv, mate)
                if k < phases:
                    partner = peers[j * phases + k]
                    for i in range(2**k):
                        n = j * ag_blocks + 2**k - 1 + i
                        block = at(spec.ag_send + n)
                        src = own(j) if i == 0 else blk(o_ref, block, j)
                        remote(src, blk(o_ref, block, j), send, recv.at[n], partner)
        local_in.wait()
        local_out = pltpu.make_async_copy(stage, o_ref.at[pl.ds(me * r, r)], lsem)
        local_out.start()
        rc._wait(o_ref.at[pl.ds(0, ag_blocks * r)], send)
        rc._wait(o_ref.at[pl.ds(0, chips * r)], msend)
        rc._wait(o_ref.at[pl.ds(0, chips * r)], mrecv)
        local_out.wait()

    kw = {"interpret": interpret} if interpret is not None else {}
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((cores * r, *x.shape[1:]), x.dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((ag_blocks * parts,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=32 << 20
        ),
        name=name or f"rotated_row_all_gather_c{cores}_r{r}",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, x)


def supports_with_meta(x_shape, x_dtype, meta_shape, meta_dtype, cores=rc.CORES):
    """Whether `all_gather_with_meta` accepts `(x, meta)` in one VMEM collective."""
    if not supports(x_shape, x_dtype, cores=cores):
        return False
    if len(meta_shape) != 2 or meta_shape[0] != x_shape[0] or meta_shape[1] != rc.LANES:
        return False
    spec = rc.spec_for(cores)
    counts = part_rows(x_shape[0], row_align(x_shape, x_dtype), parts=spec.nsub)
    m_align = row_align(meta_shape, meta_dtype)
    if any(c % m_align != 0 for c in counts):
        return False
    trail = 1
    for dim in x_shape[1:]:
        trail *= dim
    out_bytes = cores * x_shape[0] * trail * jnp.dtype(x_dtype).itemsize
    meta_bytes = cores * meta_shape[0] * meta_shape[1] * jnp.dtype(meta_dtype).itemsize
    return (out_bytes + meta_bytes) <= _ROW_AG_VMEM_MAX


def all_gather_with_meta(
    x, meta, rank, table, *, axis, dict_ids=True, interpret=None, name=None
):
    """Joint VMEM row all-gather of `x [r, ...]` and `meta [r, 128]` in one
    collective and one barrier, with overlapped per-block HBM drain.

    Bitwise identical to `(lax.all_gather(x, axis, axis=0, tiled=True),
    lax.all_gather(meta, axis, axis=0, tiled=True))`.
    """
    spec = rc.spec_for_table(table)
    cores, chips, phases, parts, ag_blocks = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.ag_blocks,
    )
    r = x.shape[0]
    if not supports_with_meta(x.shape, x.dtype, meta.shape, meta.dtype, cores=cores):
        raise ValueError(
            f"row all_gather_with_meta ({cores} cores) does not take "
            f"x={x.dtype}{x.shape}, meta={meta.dtype}{meta.shape}"
        )
    counts = part_rows(r, row_align(x.shape, x.dtype), parts=parts)
    starts = [sum(counts[:j]) for j in range(parts)]
    trail = 1
    for dim in x.shape[1:]:
        trail *= dim
    out_bytes = cores * r * trail * jnp.dtype(x.dtype).itemsize
    meta_bytes = cores * r * meta.shape[1] * jnp.dtype(meta.dtype).itemsize

    def blk(ref, block, j):
        return ref.at[pl.ds(block * r + starts[j], counts[j])]

    def vmem_kernel(
        rank_ref,
        t_ref,
        x_ref,
        m_ref,
        o_ref,
        mo_ref,
        o_buf,
        mo_buf,
        lsem,
        send,
        recv,
        msend,
        mrecv,
        meta_send,
        meta_recv,
        meta_msend,
        meta_mrecv,
    ):
        me = rank_ref[0]
        base = me * rc.TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        mate = at(spec.mate)
        mate_base = mate * rc.TABLE_WIDTH

        def mate_at(column):
            return t_ref[mate_base + column]

        peers = [
            at(spec.partner + j * phases + k)
            for j in range(parts)
            for k in range(phases)
        ]
        bsem = pltpu.get_barrier_semaphore()
        for p in [mate] + peers[:phases]:
            pl.semaphore_signal(
                bsem,
                1,
                device_id=rc._peer(p, axis, dict_ids),
                device_id_type=rc.MESH,
            )

        local_in_x = pltpu.make_async_copy(
            x_ref, o_buf.at[pl.ds(me * r, r)], lsem.at[0]
        )
        local_in_m = pltpu.make_async_copy(
            m_ref, mo_buf.at[pl.ds(me * r, r)], lsem.at[2]
        )
        local_in_x.start()
        local_in_m.start()
        pl.semaphore_wait(bsem, phases + 1)
        local_in_x.wait()
        local_in_m.wait()

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src,
                dst,
                s,
                rv,
                device_id=rc._peer(p, axis, dict_ids),
                device_id_type=rc.MESH,
            ).start()

        def drain(block, j):
            pltpu.make_async_copy(
                blk(o_buf, block, j), blk(o_ref, block, j), lsem.at[1]
            ).start()

        for j in range(parts):
            remote(blk(o_buf, me, j), blk(o_buf, me, j), msend, mrecv.at[j], mate)
            remote(
                blk(mo_buf, me, j), blk(mo_buf, me, j), meta_msend, meta_mrecv, mate
            )
        pltpu.make_async_copy(
            o_buf.at[pl.ds(me * r, r)], o_ref.at[pl.ds(me * r, r)], lsem.at[1]
        ).start()
        for k in range(phases + 1):
            for j in range(parts):
                if k > 0:
                    for i in range(2 ** (k - 1)):
                        n = j * ag_blocks + 2 ** (k - 1) - 1 + i
                        block = at(spec.ag_recv + n)
                        land = blk(o_buf, block, j)
                        mland = blk(mo_buf, block, j)
                        rc._wait(land, recv.at[n])
                        remote(land, land, msend, mrecv.at[parts + n], mate)
                        drain(block, j)
                        rc._wait(mland, meta_recv.at[n])
                        remote(mland, mland, meta_msend, meta_mrecv, mate)
                if k < phases:
                    partner = peers[j * phases + k]
                    for i in range(2**k):
                        n = j * ag_blocks + 2**k - 1 + i
                        block = at(spec.ag_send + n)
                        src = blk(o_buf, me, j) if i == 0 else blk(o_buf, block, j)
                        msrc = blk(mo_buf, me, j) if i == 0 else blk(mo_buf, block, j)
                        remote(src, blk(o_buf, block, j), send, recv.at[n], partner)
                        remote(
                            msrc,
                            blk(mo_buf, block, j),
                            meta_send,
                            meta_recv.at[n],
                            partner,
                        )
            if k == 1:
                for j in range(parts):
                    rc._wait(blk(o_buf, mate, j), mrecv.at[j])
                    drain(mate, j)
            elif k > 1:
                for j in range(parts):
                    for i in range(2 ** (k - 2)):
                        n = j * ag_blocks + 2 ** (k - 2) - 1 + i
                        mblk = mate_at(spec.ag_recv + n)
                        rc._wait(blk(o_buf, mblk, j), mrecv.at[parts + n])
                        drain(mblk, j)
        rc._wait(mo_buf.at[pl.ds(0, chips * r)], meta_mrecv)
        local_out_m = pltpu.make_async_copy(mo_buf, mo_ref, lsem.at[3])
        local_out_m.start()
        if phases == 0:
            for j in range(parts):
                rc._wait(blk(o_buf, mate, j), mrecv.at[j])
                drain(mate, j)
        else:
            for j in range(parts):
                for i in range(2 ** (phases - 1)):
                    n = j * ag_blocks + 2 ** (phases - 1) - 1 + i
                    mblk = mate_at(spec.ag_recv + n)
                    rc._wait(blk(o_buf, mblk, j), mrecv.at[parts + n])
                    drain(mblk, j)
        rc._wait(o_buf.at[pl.ds(0, ag_blocks * r)], send)
        rc._wait(o_buf.at[pl.ds(0, chips * r)], msend)
        rc._wait(mo_buf.at[pl.ds(0, ag_blocks * r)], meta_send)
        rc._wait(mo_buf.at[pl.ds(0, chips * r)], meta_msend)
        pltpu.make_async_copy(o_buf, o_ref, lsem.at[1]).wait()
        local_out_m.wait()

    kw = {"interpret": interpret} if interpret is not None else {}
    return pl.pallas_call(
        vmem_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((cores * r, *x.shape[1:]), x.dtype),
            jax.ShapeDtypeStruct((cores * r, meta.shape[1]), meta.dtype),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=(
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ),
        scratch_shapes=[
            pltpu.VMEM((cores * r, *x.shape[1:]), x.dtype),
            pltpu.VMEM((cores * r, meta.shape[1]), meta.dtype),
            pltpu.SemaphoreType.DMA((4,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((ag_blocks * parts,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((chips * parts,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((ag_blocks * parts,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(
                max(32 << 20, out_bytes + meta_bytes + (8 << 20)), 64 << 20
            ),
        ),
        name=name or f"rotated_row_all_gather_meta_c{cores}_r{r}_vmem",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, x, meta)
