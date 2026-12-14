# SPDX-License-Identifier: Apache-2.0
"""Row-parallel FP8 decode linear fused with its TP all-reduce: one Pallas kernel.

A row-parallel layer at decode (o_proj: [M <= 16, 1024] x [1024, 6144] per rank on 16
ranks) runs today as two calls -- `fp8_skinny` (the weight stream) then the small
two-shot all-reduce (`small_collectives.all_reduce`). The all-reduce starts with a
barrier round (~2.2 us on a 2x2x2 tpu7x slice) that cannot begin until the matmul's
call has ended, so it is exposed every layer. This kernel signals the barrier at entry,
lets the 6 MB weight stream hide it, and runs the same two-shot exchange on the
finished tiles in the same call:

    entry   start the scale DMA and the weight ring (all tiles in flight, fp8_skinny's
            ring); signal the barrier on every rank, self included; quantize x
    tile j  wait W_j; y = x_q . W_j (f32); out[:, tile j] = bf16(y * x_scale * w_scale)
            (`waves`) after tile 0: wait the barrier and push every owner chunk that is
            complete after each tile
    RS      after the last tile: wait the barrier; push out[:, chunk t] to rank t's slot
            `me` for every t != me; a local DMA of chunk me into slot me
    sum     wait the 15 inbound chunks (one byte-counted semaphore); sum the 16 slots in
            float32 in rank order, round once to bf16
    AG      push the sum into chunk me of every other rank's out; a local DMA into my
            own; wait the 15 inbound chunks; drain both send semaphores

Numerics are the two production kernels': the partial is fp8_skinny's expression and
the f32 sum runs over the same slots in the same (rank) order as the two-shot kernel,
so the output is bitwise the two-call path's. Every row moves (the two-shot full path).

Safety, as `small_collectives.common.barrier`: a rank writes into a peer only after the
barrier of this call, which the peer signals at entry, i.e. after it finished the
previous call; a peer's out[:, chunk me] is overwritten by my all-gather only after I
received that chunk from it, so its reduce-scatter read is complete.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MESH = pl.DeviceIdType.MESH
# The barrier group of the small all-reduce this kernel replaces
# (small_collectives.all_reduce.COLLECTIVE_ID).
COLLECTIVE_ID = 5
# Scoped VMEM of the `w_resident` call (TPU_GLMMK_S4_ATTN_PREFETCH_UV): the ring,
# the resident W_UV and o_proj rows and the all-reduce slots fit at m <= 16.
S4_RW_VMEM_LIMIT_BYTES = 16 * 1024 * 1024
LANES = 128
MAX_M = 16
# The largest block any caller may allow by default (VMEM: the 6 MB weight ring
# plus receive slots, W_UV and the output fit through 96 rows on 16 cores and
# through EXTENDED_LIMIT_M = 256 rows when explicitly opted in).
LIMIT_M = 96
EXTENDED_LIMIT_M = 256
# (k, n) -> (tile, nbuf): fp8_skinny's measured row-parallel rings.
TUNED = {
    (1024, 6144): (2048, 3),  # o_proj (TP16)
    (2048, 6144): (1024, 3),  # o_proj (TP8)
    (1536, 6144): (2048, 3),  # dense down_proj (TP8)
}


def supports(
    m: int,
    k: int,
    n: int,
    num_cores: int,
    max_m: int = MAX_M,
    limit_m: int = LIMIT_M,
) -> bool:
    """Whether a [m, k] x [k, n] row-parallel block over num_cores ranks takes the
    kernel: a measured (k, n), m <= max_m (16 unless the caller allows up to
    limit_m), and owner chunks of whole lane groups."""
    return (
        m <= min(max_m, limit_m)
        and (k, n) in TUNED
        and num_cores >= 2
        and n % num_cores == 0
        and (n // num_cores) % LANES == 0
    )


def owner_waves(num_cores: int, n: int, tile: int) -> list[list[int]]:
    """The owner chunks first complete after each tile (owner j after the tile
    holding its last column)."""
    own = n // num_cores
    waves: list[list[int]] = [[] for _ in range(n // tile)]
    for j in range(num_cores):
        waves[((j + 1) * own - 1) // tile].append(j)
    return waves


def _kernel(
    idx_ref,
    rank_ref,
    *refs,
    n,
    axis,
    t,
    n_tiles,
    nbuf,
    q_dtype,
    waves,
    uv_heads,
    use_pairs=False,
    fast_pairs=False,
    use_oneshot_pairs=False,
    w_resident=False,
):
    if uv_heads:
        (x_ref, wuv_hbm, ws_hbm, w_hbm, o_ref, xq_ref, xs_ref, wbuf, wsem, ws_vmem,
         ws_sem, *ex_refs, wuv_vmem, wuv_sem, xv_ref) = refs  # fmt: skip
        wuv_copy = pltpu.make_async_copy(wuv_hbm, wuv_vmem, wuv_sem)
        wuv_copy.start()
    else:
        (x_ref, ws_hbm, w_hbm, o_ref, xq_ref, xs_ref, wbuf, wsem, ws_vmem, ws_sem,
         *ex_refs) = refs  # fmt: skip
    s = idx_ref[0]
    me = rank_ref[0]
    own = o_ref.shape[1] // n
    bsem = pltpu.get_barrier_semaphore()
    dn = (((1,), (0,)), ((), ()))

    def peer_id(j):
        return {axis: jnp.int32(j)}

    ws_copy = pltpu.make_async_copy(ws_hbm, ws_vmem, ws_sem)
    ws_copy.start()

    if use_oneshot_pairs:
        chips = n // 2
        parity = jax.lax.rem(me, 2)

        def tile_col(j):
            step = j if j < chips else j - chips
            half = (1 - parity) if j < chips else parity
            return half * chips + jnp.int32(step)

        def copy(j):
            c_j = tile_col(j)
            cols = pl.ds(pl.multiple_of(c_j * own, LANES), own)
            return pltpu.make_async_copy(
                # w_resident: the same tile, slot and order, read from this
                # layer's VMEM-resident [k, n] rows (streamed in under the
                # attention call) instead of the HBM stack.
                w_hbm.at[:, cols] if w_resident else w_hbm.at[s, :, cols],
                wbuf.at[j % nbuf],
                wsem.at[j % nbuf],
            )
    else:

        def copy(j):
            return pltpu.make_async_copy(
                w_hbm.at[s, :, pl.ds(j * t, t)], wbuf.at[j % nbuf], wsem.at[j % nbuf]
            )

    for j in range(min(nbuf, n_tiles)):
        copy(j).start()
    for j in range(n):
        pl.semaphore_signal(bsem, 1, device_id=peer_id(j), device_id_type=MESH)

    if uv_heads:
        # The value up-projection of each head, as the bmm it replaces: the
        # latent in its own dtype times W_UV, f32 accumulation, rounded to the
        # activation dtype.
        wuv_copy.wait()
        c = x_ref.shape[1] // uv_heads
        v = wuv_vmem.shape[2]
        for h in range(uv_heads):
            y_h = jax.lax.dot_general(
                x_ref[:, h * c : (h + 1) * c],
                wuv_vmem[h].astype(x_ref.dtype),
                dn,
                preferred_element_type=jnp.float32,
            )
            xv_ref[:, h * v : (h + 1) * v] = y_h.astype(xv_ref.dtype)
        x = xv_ref[...]
    else:
        x = x_ref[...]

    # Activation quant: fp8_skinny._kernel's formula (bit-identical x_q and scale).
    q_max = float(jnp.finfo(q_dtype).max)
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(
        jnp.float32
    ) * jnp.float32(1.0 / q_max)
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    x_q = jnp.clip(
        x.astype(jnp.float32) * (jnp.float32(1.0) / scale), -q_max, q_max
    ).astype(q_dtype)
    xq_ref[...] = x_q.astype(xq_ref.dtype)
    xs_ref[...] = scale

    def chunk(j):
        return o_ref.at[:, pl.ds(j * own, own)]

    if use_oneshot_pairs:
        (pass1_buf, mates, chip_sums, all_recv, send0, recv0, bc_send,
         bc_recv, mag_send, mag_recv) = ex_refs  # fmt: skip
        chips = n // 2
        parity = jax.lax.rem(me, 2)
        chip = jax.lax.div(me, 2)
        mate = jax.lax.bitwise_xor(me, 1)

        def o_slot(c_id):
            return o_ref.at[:, pl.ds(pl.multiple_of(c_id * own, LANES), own)]

        # Pass 1: compute the half owned by mate and push each tile on-chip.
        for step in range(chips):
            copy(step).wait()
            y = jax.lax.dot_general(
                xq_ref[...], wbuf[step % nbuf], dn, preferred_element_type=jnp.float32
            )
            if step == 0:
                ws_copy.wait()
            ws_c = jnp.where(
                parity == 0,
                ws_vmem[:, pl.ds((chips + step) * own, own)],
                ws_vmem[:, pl.ds(step * own, own)],
            )
            pass1_buf[step] = (y * xs_ref[...] * ws_c).astype(o_ref.dtype)
            if step + nbuf < n_tiles:
                copy(step + nbuf).start()
            if step == 0:
                pl.semaphore_wait(bsem, n)
            pltpu.make_async_remote_copy(
                src_ref=pass1_buf.at[step],
                dst_ref=mates.at[step],
                send_sem=send0,
                recv_sem=recv0.at[step],
                device_id=peer_id(mate),
                device_id_type=MESH,
            ).start()

        # Pass 2: compute own half, combine with mate's Pass-1 chunk, and
        # broadcast directly to all same-parity remote chips (one ICI round!).
        for step in range(chips):
            j = chips + step
            copy(j).wait()
            y = jax.lax.dot_general(
                xq_ref[...], wbuf[j % nbuf], dn, preferred_element_type=jnp.float32
            )
            ws_c = jnp.where(
                parity == 0,
                ws_vmem[:, pl.ds(step * own, own)],
                ws_vmem[:, pl.ds((chips + step) * own, own)],
            )
            own_val = (y * xs_ref[...] * ws_c).astype(o_ref.dtype)
            if j + nbuf < n_tiles:
                copy(j + nbuf).start()
            m_s = mates.at[step]
            pltpu.make_async_copy(m_s, m_s, recv0.at[step]).wait()
            cs = (own_val.astype(jnp.float32) + mates[step].astype(jnp.float32)).astype(
                chip_sums.dtype
            )
            chip_sums[step] = cs
            for c_k in range(chips):

                @pl.when(chip == c_k)
                def _(c_k=c_k, step=step, cs=cs):
                    all_recv[step, c_k] = cs

            for d in range(1, chips):
                to_chip = jax.lax.rem(chip + d, chips)
                pltpu.make_async_remote_copy(
                    src_ref=chip_sums.at[step],
                    dst_ref=all_recv.at[step, chip],
                    send_sem=bc_send.at[step],
                    recv_sem=bc_recv.at[step],
                    device_id=peer_id(2 * to_chip + parity),
                    device_id_type=MESH,
                ).start()

        # Reduce in ascending chip order and swap reduced halves on-chip (0 ICI).
        for step in range(chips):
            bc_slots = all_recv.at[step, pl.ds(0, chips - 1)]
            pltpu.make_async_copy(bc_slots, bc_slots, bc_recv.at[step]).wait()
            acc = all_recv[step, 0].astype(jnp.float32)
            for c_idx in range(1, chips):
                acc = acc + all_recv[step, c_idx].astype(jnp.float32)
            red_s = acc.astype(o_ref.dtype)

            @pl.when(parity == 0)
            def _(step=step, red_s=red_s):
                o_ref[:, pl.ds(step * own, own)] = red_s

            @pl.when(parity == 1)
            def _(step=step, red_s=red_s):
                o_ref[:, pl.ds((chips + step) * own, own)] = red_s

            my_o = o_slot(parity * chips + step)
            pltpu.make_async_remote_copy(
                src_ref=my_o,
                dst_ref=my_o,
                send_sem=mag_send,
                recv_sem=mag_recv.at[step],
                device_id=peer_id(mate),
                device_id_type=MESH,
            ).start()

        for step in range(chips):
            mate_o = o_slot((1 - parity) * chips + step)
            pltpu.make_async_copy(mate_o, mate_o, mag_recv.at[step]).wait()

        pltpu.make_async_copy(pass1_buf, pass1_buf, send0).wait()
        for step in range(chips):
            bc_slots = all_recv.at[step, pl.ds(0, chips - 1)]
            pltpu.make_async_copy(bc_slots, bc_slots, bc_send.at[step]).wait()
        pltpu.make_async_copy(chip_sums, chip_sums, mag_send).wait()
        return

    if use_pairs:
        # The chip-pair schedule (TPU_FUSED_OPROJ_AR_FAST_PAIRS).
        (mates, chip_sums, send0, recv0, slices, red, rs_send,
         rs_recv, ag_send, ag_recv) = ex_refs  # fmt: skip
        chips = n // 2
        parity = jax.lax.rem(me, 2)
        chip = jax.lax.div(me, 2)
        mate = jax.lax.bitwise_xor(me, 1)
        mine = parity * chips + chip

        def push_mate_chunk_fp(o):
            @pl.when(parity != jnp.int32(o // chips))
            def _():
                pltpu.make_async_remote_copy(
                    src_ref=chunk(o),
                    dst_ref=mates.at[o % chips],
                    send_sem=send0,
                    recv_sem=recv0.at[o % chips],
                    device_id=peer_id(mate),
                    device_id_type=MESH,
                ).start()

        def pack_and_send_rs(p, k):
            """Wait mate's chunk k, form chip pair sum, and launch inter-chip RS
            into receiver k's slot `(k - chip) % chips - 1` (k != chip)."""
            m_k = mates.at[k]
            pltpu.make_async_copy(m_k, m_k, recv0.at[k]).wait()
            pair_f32 = o_ref[:, pl.ds((p * chips + k) * own, own)].astype(
                jnp.float32
            ) + mates[k].astype(jnp.float32)
            chip_sums[k] = pair_f32.astype(chip_sums.dtype)
            s_idx = jax.lax.rem(jnp.int32(k) - chip + chips, chips) - 1
            pltpu.make_async_remote_copy(
                src_ref=chip_sums.at[k],
                dst_ref=slices.at[s_idx],
                send_sem=rs_send,
                recv_sem=rs_recv,
                device_id=peer_id(2 * k + p),
                device_id_type=MESH,
            ).start()

        wave_of = owner_waves(n, o_ref.shape[1], t) if waves else None
        # Schedule remote Stage-2 RS for chunk k one o_proj tile after its
        # owner completes so mate's on-chip DMA overlaps the next matmul tile.
        early_rs: list[list[list[int]]] = [
            [[] for _ in range(n_tiles)] for _ in range(2)
        ]
        late_rs: list[list[int]] = [[], []]
        if wave_of is not None:
            tile_of = [0] * n
            for tile_j, owners in enumerate(wave_of):
                for o in owners:
                    tile_of[o] = tile_j
            for p in range(2):
                for k in range(chips):
                    tj = tile_of[p * chips + k]
                    if tj + 1 < n_tiles:
                        early_rs[p][tj + 1].append(k)
                    else:
                        late_rs[p].append(k)
        else:
            for p in range(2):
                late_rs[p] = list(range(chips))

        for j in range(n_tiles):
            copy(j).wait()
            y = jax.lax.dot_general(
                xq_ref[...], wbuf[j % nbuf], dn, preferred_element_type=jnp.float32
            )
            if j == 0:
                ws_copy.wait()
            cols = slice(j * t, (j + 1) * t)
            o_ref[:, cols] = (y * xs_ref[...] * ws_vmem[:, cols]).astype(o_ref.dtype)
            if j + nbuf < n_tiles:
                copy(j + nbuf).start()
            if wave_of is not None:
                if j == 0:
                    pl.semaphore_wait(bsem, n)
                for o in wave_of[j]:
                    push_mate_chunk_fp(o)
                for p in range(2):
                    if early_rs[p][j]:

                        @pl.when(parity == p)
                        def _(p=p, ks=early_rs[p][j]):
                            for k in ks:

                                @pl.when(jnp.int32(k) != chip)
                                def _(p=p, k=k):
                                    pack_and_send_rs(p, k)

        if wave_of is None:
            pl.semaphore_wait(bsem, n)
            for o in range(n):
                push_mate_chunk_fp(o)

        for p in range(2):
            if late_rs[p]:

                @pl.when(parity == p)
                def _(p=p, ks=late_rs[p]):
                    for k in ks:

                        @pl.when(jnp.int32(k) != chip)
                        def _(p=p, k=k):
                            pack_and_send_rs(p, k)

        # Own chip's pair sum stays in f32 (no local quant/DMA/dequant) while
        # all chips - 1 inter-chip RS DMAs are already in flight.
        m_own = mates.at[chip]
        pltpu.make_async_copy(m_own, m_own, recv0.at[chip]).wait()
        own_o = o_ref.at[:, pl.ds(pl.multiple_of(mine * own, LANES), own)]
        acc = own_o[...].astype(jnp.float32) + mates[chip].astype(jnp.float32)
        acc = acc.astype(x_ref.dtype).astype(jnp.float32)

        # Drain Stage-0 send before AG writes directly into o_ref.
        pltpu.make_async_copy(mates, mates, send0).wait()
        pltpu.make_async_copy(slices, slices, rs_recv).wait()
        for c_idx in range(chips - 1):
            acc = acc + slices[c_idx].astype(jnp.float32)
        red_val = acc.astype(red.dtype)
        red[...] = red_val
        own_o[...] = red_val

        def o_slot(c_id):
            return o_ref.at[:, pl.ds(pl.multiple_of(c_id * own, LANES), own)]

        def send_o_chunk(src, c_id, to):
            pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=o_slot(c_id),
                send_sem=ag_send,
                recv_sem=ag_recv.at[c_id],
                device_id=peer_id(to),
                device_id_type=MESH,
            ).start()

        def land_o_chunk(c_id):
            view = o_slot(c_id)
            pltpu.make_async_copy(view, view, ag_recv.at[c_id]).wait()

        for step in range(1, chips):
            send_o_chunk(red, mine, 2 * jax.lax.rem(chip + step, chips) + parity)
        send_o_chunk(red, mine, mate)
        for step in range(1, chips):
            c_id = parity * chips + jax.lax.rem(chip + chips - step, chips)
            land_o_chunk(c_id)
            send_o_chunk(o_slot(c_id), c_id, mate)
        for i in range(chips):
            land_o_chunk((1 - parity) * chips + i)
        pltpu.make_async_copy(slices, slices, rs_send).wait()
        ag_drain = o_ref.at[:, pl.ds(0, (n - 1) * own)]
        pltpu.make_async_copy(ag_drain, ag_drain, ag_send).wait()
        return

    recv, red, rs_send, rs_recv, ag_send, ag_recv, loc = ex_refs

    def push_owner(j):
        @pl.when(jnp.int32(j) != me)
        def _():
            pltpu.make_async_remote_copy(
                src_ref=chunk(j),
                dst_ref=recv.at[me],
                send_sem=rs_send,
                recv_sem=rs_recv,
                device_id=peer_id(j),
                device_id_type=MESH,
            ).start()

        @pl.when(jnp.int32(j) == me)
        def _():
            pltpu.make_async_copy(chunk(j), recv.at[j], loc.at[0]).start()

    wave_of = owner_waves(n, o_ref.shape[1], t) if waves else None
    for j in range(n_tiles):
        copy(j).wait()
        y = jax.lax.dot_general(
            xq_ref[...], wbuf[j % nbuf], dn, preferred_element_type=jnp.float32
        )
        if j == 0:
            ws_copy.wait()
        cols = slice(j * t, (j + 1) * t)
        o_ref[:, cols] = (y * xs_ref[...] * ws_vmem[:, cols]).astype(o_ref.dtype)
        if j + nbuf < n_tiles:
            copy(j + nbuf).start()
        if wave_of is not None:
            if j == 0:
                pl.semaphore_wait(bsem, n)
            for o in wave_of[j]:
                push_owner(o)
    if wave_of is None:
        pl.semaphore_wait(bsem, n)
        for o in range(n):
            push_owner(o)

    slots = recv.at[pl.ds(0, n - 1)]  # the byte count of (n - 1) inbound chunks
    pltpu.make_async_copy(recv.at[0], recv.at[0], loc.at[0]).wait()
    pltpu.make_async_copy(slots, slots, rs_recv).wait()
    acc = recv[0].astype(jnp.float32)
    for r in range(1, n):
        acc = acc + recv[r].astype(jnp.float32)
    red[...] = acc.astype(red.dtype)

    dst_me = o_ref.at[:, pl.ds(pl.multiple_of(me * own, LANES), own)]
    for j in range(n):

        @pl.when(jnp.int32(j) != me)
        def _(j=j):
            pltpu.make_async_remote_copy(
                src_ref=red,
                dst_ref=dst_me,
                send_sem=ag_send,
                recv_sem=ag_recv,
                device_id=peer_id(j),
                device_id_type=MESH,
            ).start()

    own_ag = pltpu.make_async_copy(red, dst_me, loc.at[1])
    own_ag.start()
    own_ag.wait()
    pltpu.make_async_copy(slots, slots, ag_recv).wait()
    pltpu.make_async_copy(slots, slots, rs_send).wait()
    pltpu.make_async_copy(slots, slots, ag_send).wait()


@functools.cache
def _build(
    m,
    k,
    n_out,
    n_stack,
    w_dtype,
    x_dtype,
    num_cores,
    axis,
    waves,
    uv=None,
    use_pairs=False,
    fast_pairs=False,
    use_oneshot_pairs=False,
    w_resident=False,
):
    """`uv` = (heads, latent width, latent dtype, W_UV dtype): the kernel takes the
    latent [m, heads * latent width] and W_UV [heads, latent width, k / heads]
    and projects it first (x_dtype is then the activation dtype)."""
    t, nbuf = TUNED[(k, n_out)]
    own = n_out // num_cores
    if use_oneshot_pairs:
        t = own
    n_tiles = n_out // t
    nbuf = max(1, min(nbuf, n_tiles))
    scratch = [
        pltpu.VMEM((m, k), jnp.bfloat16),  # x_q (fp8 values held as bf16)
        pltpu.VMEM((m, 1), jnp.float32),  # x scale
        pltpu.VMEM((nbuf, k, t), w_dtype),  # weight ring
        pltpu.SemaphoreType.DMA((nbuf,)),
        pltpu.VMEM((1, n_out), jnp.float32),  # weight scale
        pltpu.SemaphoreType.DMA,
    ]
    if use_oneshot_pairs:
        chips = num_cores // 2
        scratch += [
            pltpu.VMEM((chips, m, own), x_dtype),  # Pass-1 chunks for mate
            pltpu.VMEM((chips, m, own), x_dtype),  # mate's chunks
            pltpu.VMEM((chips, m, own), x_dtype),  # chip pair sums
            pltpu.VMEM((chips, chips, m, own), x_dtype),  # broadcast receive
            pltpu.SemaphoreType.DMA,  # mate send
            pltpu.SemaphoreType.DMA((chips,)),  # mate receive per step
            pltpu.SemaphoreType.DMA((chips,)),  # broadcast send per step
            pltpu.SemaphoreType.DMA((chips,)),  # broadcast receive per step
            pltpu.SemaphoreType.DMA,  # mate AG send
            pltpu.SemaphoreType.DMA((chips,)),  # mate AG receive per step
        ]
    elif use_pairs:
        chips = num_cores // 2
        scratch += [
            pltpu.VMEM((chips, m, own), x_dtype),  # mate's chunks
            pltpu.VMEM((chips, m, own), x_dtype),  # chip pair sums
            pltpu.SemaphoreType.DMA,  # mate send
            pltpu.SemaphoreType.DMA((chips,)),  # mate receive per chunk
            pltpu.VMEM((chips - 1, m, own), x_dtype),  # remote chip-sum RS slices
            pltpu.VMEM((m, own), x_dtype),  # my summed chunk
            pltpu.SemaphoreType.DMA,  # reduce-scatter send
            pltpu.SemaphoreType.DMA,  # reduce-scatter receive
            pltpu.SemaphoreType.DMA,  # all-gather send
            pltpu.SemaphoreType.DMA((num_cores,)),  # all-gather receive per chunk
        ]
    else:
        scratch += [
            pltpu.VMEM((num_cores, m, own), x_dtype),  # receive slots, by sender rank
            pltpu.VMEM((m, own), x_dtype),  # my summed chunk
            pltpu.SemaphoreType.DMA,  # reduce-scatter send
            pltpu.SemaphoreType.DMA,  # reduce-scatter receive
            pltpu.SemaphoreType.DMA,  # all-gather send
            pltpu.SemaphoreType.DMA,  # all-gather receive
            pltpu.SemaphoreType.DMA((2,)),  # local copies
        ]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [vmem, hbm, hbm]
    heads = 0
    if uv is not None:
        heads, latent, _, wuv_dtype = uv
        scratch += [
            pltpu.VMEM((heads, latent, k // heads), wuv_dtype),  # W_UV
            pltpu.SemaphoreType.DMA,
            pltpu.VMEM((m, k), x_dtype),  # the projected values
        ]
        in_specs = [vmem, hbm, hbm, hbm]
    if w_resident:
        # W_UV and this layer's o_proj rows [k, n] arrive VMEM-resident (the
        # attention call's prefetch outputs); the o_proj scale stays in HBM.
        if not (heads and use_oneshot_pairs):
            raise ValueError("w_resident needs the W_UV form with oneshot pairs")
        in_specs = [vmem, vmem, hbm, vmem]
    kern = functools.partial(
        _kernel,
        n=num_cores,
        axis=axis,
        t=t,
        n_tiles=n_tiles,
        nbuf=nbuf,
        q_dtype=w_dtype,
        waves=waves,
        uv_heads=heads,
        use_pairs=use_pairs,
        fast_pairs=fast_pairs,
        use_oneshot_pairs=use_oneshot_pairs,
        **({"w_resident": True} if w_resident else {}),
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        in_specs=in_specs,
        out_specs=vmem,
        scratch_shapes=scratch,
    )
    uv_tag = "uv_" if uv else ""
    if use_oneshot_pairs:
        pairs_tag = "_oneshot_pairs"
    elif use_pairs:
        pairs_tag = "_pairs_fp"
    else:
        pairs_tag = ""
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m, n_out), x_dtype),
        grid_spec=grid_spec,
        compiler_params=(
            # w_resident: an explicit scoped limit, so the resident operands
            # fit beside the call (the default limit reserves all of VMEM).
            pltpu.CompilerParams(
                collective_id=COLLECTIVE_ID, vmem_limit_bytes=S4_RW_VMEM_LIMIT_BYTES
            )
            if w_resident
            else pltpu.CompilerParams(collective_id=COLLECTIVE_ID)
        ),
        name=(
            f"fp8_{uv_tag}oproj_all_reduce{pairs_tag}{'_w' if waves else ''}"
            f"{'_rw' if w_resident else ''}_m{m}_k{k}_n{n_out}"
        ),
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_constrained(call, idx, rank, x, w_s2, w_stack):
    # Scale and weight constrained to HBM, as fp8_skinny's scale_dma + hbm_pin.
    return call(
        idx,
        rank,
        x,
        pltpu.with_memory_space_constraint(w_s2, pltpu.HBM),
        pltpu.with_memory_space_constraint(w_stack, pltpu.HBM),
    )


def _forms(m, num_cores, pair_rows, fast_pairs, oneshot_pairs_max_m):
    """(use_pairs, use_oneshot_pairs) for a block of m rows: the one-shot chip-pair
    form for m <= oneshot_pairs_max_m, else the chip-pair schedule
    (fast_pairs) from pair_rows rows, else the flat two-shot."""
    can_pair = num_cores >= 4 and num_cores % 2 == 0
    use_oneshot_pairs = 0 < m <= oneshot_pairs_max_m and can_pair
    use_pairs = (not use_oneshot_pairs) and 0 < pair_rows <= m and can_pair
    if use_pairs and not fast_pairs:
        raise ValueError("the chip-pair form needs fast_pairs")
    return use_pairs, use_oneshot_pairs


def fp8_matmul_all_reduce_stacked(
    x,
    w_stack,
    idx,
    w_s,
    rank,
    *,
    num_cores,
    axis,
    waves=False,
    pair_rows=0,
    fast_pairs=False,
    oneshot_pairs_max_m=0,
    max_m=MAX_M,
    limit_m=LIMIT_M,
):
    """sum over the num_cores ranks of mesh axis `axis` of
    fp8_skinny(x, w_stack[idx[0]], w_s), inside a shard_map over that axis.

    x bf16 [m <= max_m, k]; w_stack fp8_e4m3fn [L, k, n] (K-major); idx, rank int32 [1]
    (rank = this core's index on the axis, as data); w_s f32 [n] -> bf16 [m, n].
    """
    m, k = x.shape
    n_stack, _, n_out = w_stack.shape
    if not supports(m, k, n_out, num_cores, max_m, limit_m):
        raise ValueError(
            f"[{m}, {k}] x [{k}, {n_out}] over {num_cores} ranks: unsupported"
        )
    use_pairs, use_oneshot_pairs = _forms(
        m, num_cores, pair_rows, fast_pairs, oneshot_pairs_max_m
    )
    call = _build(
        m,
        k,
        n_out,
        n_stack,
        w_stack.dtype,
        x.dtype,
        num_cores,
        axis,
        waves,
        None,
        use_pairs,
        use_pairs,
        use_oneshot_pairs,
    )
    w_s2 = w_s.reshape(1, n_out).astype(jnp.float32)
    rank_i32 = rank.reshape(1).astype(jnp.int32)
    return _call_constrained(
        call, idx.reshape(1).astype(jnp.int32), rank_i32, x, w_s2, w_stack
    )


def fp8_matmul_all_reduce(
    x,
    w_q,
    w_s,
    rank,
    *,
    num_cores,
    axis,
    waves=False,
    pair_rows=0,
    fast_pairs=False,
    oneshot_pairs_max_m=0,
    max_m=MAX_M,
    limit_m=LIMIT_M,
):
    """`fp8_matmul_all_reduce_stacked` on one [k, n] weight."""
    return fp8_matmul_all_reduce_stacked(
        x,
        w_q[None],
        jnp.zeros((1,), jnp.int32),
        w_s,
        rank,
        num_cores=num_cores,
        axis=axis,
        waves=waves,
        pair_rows=pair_rows,
        fast_pairs=fast_pairs,
        oneshot_pairs_max_m=oneshot_pairs_max_m,
        max_m=max_m,
        limit_m=limit_m,
    )


def supports_uv(
    m, heads, latent, k, n, num_cores, max_m=MAX_M, limit_m=LIMIT_M
) -> bool:
    """Whether a latent [m, heads * latent] through W_UV [heads, latent, k / heads]
    into a [k, n] row-parallel block takes the kernel: `supports` for the block,
    and lane-aligned head slices on both sides."""
    return (
        supports(m, k, n, num_cores, max_m, limit_m)
        and heads > 0
        and k % heads == 0
        and latent % LANES == 0
        and (k // heads) % LANES == 0
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_uv_constrained(call, idx, rank, x_lat, w_uv, w_s2, w_stack):
    return call(
        idx,
        rank,
        x_lat,
        pltpu.with_memory_space_constraint(w_uv, pltpu.HBM),
        pltpu.with_memory_space_constraint(w_s2, pltpu.HBM),
        pltpu.with_memory_space_constraint(w_stack, pltpu.HBM),
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_uv_resident(call, idx, rank, x_lat, w_uv_res, w_s2, w_res):
    # W_UV and the [k, n] o_proj rows are the attention call's VMEM outputs and
    # stay where they are; only the o_proj scale is pinned to HBM.
    return call(
        idx,
        rank,
        x_lat,
        w_uv_res,
        pltpu.with_memory_space_constraint(w_s2, pltpu.HBM),
        w_res,
    )


def fp8_uv_matmul_all_reduce(
    x_lat, w_uv, w_q, w_s, rank, *, num_cores, axis, out_dtype, waves=False,
    pair_rows=0, fast_pairs=False, oneshot_pairs_max_m=0, max_m=MAX_M,
    limit_m=LIMIT_M, w_resident=False,
):  # fmt: skip
    """The sum over the num_cores ranks of mesh axis `axis` of fp8_skinny(v, w_q, w_s)
    with v = the per-head bmm of x_lat [m, heads * latent] and w_uv [heads, latent,
    k / heads] rounded to out_dtype, inside a shard_map over that axis: the value
    up-projection, the output projection and its all-reduce in one kernel.

    `w_resident` (TPU_GLMMK_S4_ATTN_PREFETCH_UV): `w_uv` and `w_q` are the
    VMEM-resident copies the sparse attention call prefetched; the arithmetic
    is unchanged (same ring tiles, slots and order). Oneshot pairs only."""
    m, width = x_lat.shape
    heads, latent, v = w_uv.shape
    k, n_out = w_q.shape
    if width != heads * latent or heads * v != k:
        raise ValueError(f"latent {x_lat.shape}, W_UV {w_uv.shape}, w {w_q.shape}")
    if not supports_uv(m, heads, latent, k, n_out, num_cores, max_m, limit_m):
        raise ValueError(
            f"[{m}, {width}] -> [{k}, {n_out}] over {num_cores} ranks: unsupported"
        )
    use_pairs, use_oneshot_pairs = _forms(
        m, num_cores, pair_rows, fast_pairs, oneshot_pairs_max_m
    )
    uv = (heads, latent, jnp.dtype(x_lat.dtype).name, w_uv.dtype)
    call = _build(
        m,
        k,
        n_out,
        1,
        w_q.dtype,
        jnp.dtype(out_dtype),
        num_cores,
        axis,
        waves,
        uv,
        use_pairs,
        use_pairs,
        use_oneshot_pairs,
        **({"w_resident": True} if w_resident else {}),
    )
    w_s2 = w_s.reshape(1, n_out).astype(jnp.float32)
    if w_resident:
        return _call_uv_resident(
            call,
            jnp.zeros((1,), jnp.int32),
            rank.reshape(1).astype(jnp.int32),
            x_lat,
            w_uv,
            w_s2,
            w_q,
        )
    return _call_uv_constrained(
        call,
        jnp.zeros((1,), jnp.int32),
        rank.reshape(1).astype(jnp.int32),
        x_lat,
        w_uv,
        w_s2,
        w_q[None],
    )
