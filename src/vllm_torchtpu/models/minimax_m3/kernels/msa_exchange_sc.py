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
"""The head-parallel MSA page exchange issued by the SparseCore
(TPU_MINIMAX_M3_DCP_EXCHANGE_SC).

`msa_dcp_heads.exchange_head_pages_start` issues ~4 remote DMA descriptors
per live page from the TensorCore and stays in the kernel while the
bounded descriptor queue drains, i.e. for the transfer. This kernel moves
the same bytes into the same slots (forwarding exchange with the scale
rows riding: part ``j`` of every rank to replica ``j`` of every KV head,
then each replica forwards what it received to the head's other replicas)
from the SparseCore's scalar subcores. XLA runs it as an asynchronous
SparseCore call (``call-start`` .. ``call-done``), so the TensorCore runs
the work in between while the pages move.

Worker ``w`` (scalar subcore ``w`` of ``num_cores``) handles the page slots
``i = w, w + W, ...`` of each part. Every DMA and semaphore signal targets
the same worker on the peer chip, so a worker only waits for the traffic
of its own index: no cross-worker synchronization."""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


@functools.cache
def _scalar_mesh(num_cores: int) -> plsc.ScalarSubcoreMesh:
    # Reads the device's SparseCore info: built once, outside any trace
    # that changes the mesh context.
    return plsc.ScalarSubcoreMesh(axis_name="core", num_cores=num_cores)


def exchange_head_pages_sc(
    kv_cache: jax.Array,
    scale_cache: jax.Array,
    pages: jax.Array,
    live: jax.Array,
    *,
    axis: str,
    dcp: int,
    replicas: int,
    head_width: int,
    scale_row0: int = 0,
    num_cores: int = 2,
    interpret: bool = False,
    block_tables: jax.Array | None = None,
    request_base: jax.Array | None = None,
    request_blocks: jax.Array | None = None,
    sparse: bool = False,
    into: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`msa_dcp_heads.exchange_head_pages` (``direct=False``, scale rows
    riding) on the SparseCore: ``(out [replicas, dcp, part, S / 8, 4,
    head_width], sc_out [replicas, dcp, part, SCALE_ROWS, 128])`` with the
    same bytes in the live slots (`msa_dcp_heads.live_part`); scale rows
    ``2:`` and the dead slots are unset. Called inside a ``shard_map`` over
    `axis`; `kv_cache` / `scale_cache` are this rank's ``[pool, S / 8, 4,
    heads * head_width]`` u8 cache and ``[pool, SCALE_ROWS, 128]`` f32
    scale pages, both in HBM.

    `block_tables` (``[max_num_seqs, width]``, with `request_base` /
    `request_blocks` ``[max_num_seqs]``; then `pages` is only its shape's
    carrier): the kernel builds the page list itself, logical block
    ``request_base[q] + t`` = ``block_tables[q, t]`` for ``t <
    request_blocks[q]`` (0 blocks: not in the round), buffer slot ``j *
    part + i`` = logical block ``i * replicas + j`` (`round_pages`). Its
    operands are then ready at the start of the step, ahead of any gather
    of the block table.

    `sparse` (with a page list): live slots whose page is negative are
    not moved, so one round's slots can be exchanged in two calls (e.g. the
    pages cached before the step first, the step's own pages after its
    write). Every rank must skip the same slots. `into` (``(out,
    sc_out)``, a previous call's outputs): the moved slots are written into
    those buffers in place and the others keep their bytes."""
    _, rows, packing, width = kv_cache.shape
    heads = dcp // replicas
    if kv_cache.dtype != jnp.uint8 or width != heads * head_width:
        raise ValueError(f"4-bit caches of {heads} KV heads only, got {kv_cache.shape}")
    if replicas < 2:
        raise ValueError("the SparseCore exchange forwards: two or more replicas")
    if scale_cache.dtype != jnp.float32 or scale_cache.shape[1] < scale_row0 + 2 * heads:
        raise ValueError(f"scale pages {scale_cache.shape} miss K/V rows")
    num_pages = pages.shape[0]
    part = num_pages // replicas
    if sparse and block_tables is not None:
        raise ValueError("sparse page lists are given, not built from the block table")
    num_workers = num_cores
    mesh_t = pl.DeviceIdType.MESH
    in_kernel = block_tables is not None
    if in_kernel:
        # (live, request_base..., request_blocks...) in one SMEM copy; the
        # block table rows come in chunks of `chunk` entries.
        max_num_seqs, bt_width = block_tables.shape
        chunk = math.gcd(bt_width, 128)
        meta = jnp.concatenate(
            [live.reshape(1), request_base.reshape(-1), request_blocks.reshape(-1)]
        ).astype(jnp.int32)
        tables = block_tables.reshape(-1).astype(jnp.int32)
    else:
        # (live, pages...) in one SMEM copy.
        meta = jnp.concatenate([live.reshape(1).astype(jnp.int32), pages.astype(jnp.int32)])

    def kernel(meta_hbm, *refs):
        if in_kernel:
            bt_hbm, kv_hbm, sc_hbm, out_ref, sco_ref, meta_s, pages_s, stage = refs[:8]
            ready, send, recv, fwd, ssend, srecv, sfwd = refs[8:]
        else:
            kv_hbm, sc_hbm, out_ref, sco_ref, meta_s, ready, send, recv, fwd, ssend, srecv, sfwd = refs
        w = lax.axis_index("core")
        pltpu.sync_copy(meta_hbm, meta_s)
        if in_kernel:

            def fill(q, carry):
                base, n = meta_s[1 + q], meta_s[1 + max_num_seqs + q]

                def copy_chunk(c, carry):
                    pltpu.sync_copy(bt_hbm.at[pl.ds(q * bt_width + c * chunk, chunk)], stage)

                    def put(t, carry):
                        pages_s[base + c * chunk + t] = stage[t]
                        return carry

                    return lax.fori_loop(0, jnp.minimum(chunk, n - c * chunk), put, carry)

                return lax.fori_loop(0, (n + chunk - 1) // chunk, copy_chunk, carry)

            lax.fori_loop(0, max_num_seqs, fill, 0)

            def page_of(j, i):
                return pages_s[i * replicas + j]

        else:

            def page_of(j, i):
                return meta_s[1 + j * part + i]

        me = lax.axis_index(axis)
        replica = me % replicas
        counts = [jnp.clip((meta_s[0] - j + replicas - 1) // replicas, 0, part) for j in range(replicas)]
        # Slots of each part this worker handles.
        mine_of = [jnp.maximum((c - w + num_workers - 1) // num_workers, 0) for c in counts]
        mine = mine_of[0]
        for j in range(1, replicas):
            mine = jnp.where(replica == j, mine_of[j], mine)

        def moved(j, i):
            return page_of(j, i) >= 0

        def if_moved(j, i):
            # Unconditional unless `sparse`: the dense program is unchanged.
            return pl.when(moved(j, i)) if sparse else lambda body: body()

        # Of those, the slots moved (every slot unless `sparse`).
        moved_of = mine_of
        if sparse:

            def count(j):
                def body(t, n):
                    return n + moved(j, w + t * num_workers).astype(jnp.int32)

                return lax.fori_loop(0, mine_of[j], body, jnp.int32(0))

            moved_of = [count(j) for j in range(replicas)]
        moved_mine = moved_of[0]
        for j in range(1, replicas):
            moved_mine = jnp.where(replica == j, moved_of[j], moved_mine)
        # Every rank has entered the kernel: its outputs and semaphores exist.
        for d in range(dcp):
            pl.semaphore_signal(ready, 1, device_id={axis: jnp.int32(d)}, device_id_type=mesh_t)
        pl.semaphore_wait(ready, dcp)

        def remote(src, dst, send_sem, recv_sem, device):
            return pltpu.make_async_remote_copy(
                src, dst, send_sem, recv_sem, device_id={axis: device}, device_id_type=mesh_t
            )

        def retire(n, sem, sc_sem):
            page, rows2 = out_ref.at[0, 0, 0], sco_ref.at[0, 0, 0, pl.ds(0, 2)]

            def body(t, carry):
                pltpu.make_async_copy(page, page, sem).wait()
                pltpu.make_async_copy(rows2, rows2, sc_sem).wait()
                return carry

            lax.fori_loop(0, n, body, 0)

        # First stage: part j's slot i to rank d = head * replicas + j.
        for j in range(replicas):

            def first(t, carry, j=j):
                i = w + t * num_workers
                page = page_of(j, i)

                @if_moved(j, i)
                def _():
                    for head in range(heads):
                        d = head * replicas + j
                        columns = pl.ds(head * head_width, head_width)
                        remote(kv_hbm.at[page, :, :, columns], out_ref.at[j, me, i], send, recv, d).start()  # fmt: skip
                        remote(sc_hbm.at[page, pl.ds(scale_row0 + 2 * head, 2)],
                               sco_ref.at[j, me, i, pl.ds(0, 2)], ssend, srecv, d).start()  # fmt: skip

                return carry

            lax.fori_loop(0, mine_of[j], first, 0)
        # My part from every source rank, then on to the head's other replicas.
        retire(moved_mine * dcp, recv, srecv)

        def forward(t, carry):
            i = w + t * num_workers

            @if_moved(replica, i)
            def _():
                for k in range(1, replicas):
                    peer = me - replica + (replica + k) % replicas
                    for src in range(dcp):
                        pg = out_ref.at[replica, src, i]
                        remote(pg, pg, send, fwd, peer).start()
                        rw = sco_ref.at[replica, src, i, pl.ds(0, 2)]
                        remote(rw, rw, ssend, sfwd, peer).start()

            return carry

        lax.fori_loop(0, mine, forward, 0)
        retire(sum(moved_of) * heads + moved_mine * (replicas - 1) * dcp, send, ssend)
        retire((sum(moved_of) - moved_mine) * dcp, fwd, sfwd)

    dma = pltpu.SemaphoreType.DMA(())
    # Every slot moved twice (first stage and forward), read and written.
    slot_bytes = rows * packing * head_width + 2 * scale_cache.shape[-1] * 4
    moved_bytes = 2 * 2 * replicas * dcp * part * slot_bytes
    out_type = (
        jax.ShapeDtypeStruct((replicas, dcp, part, rows, packing, head_width), jnp.uint8),
        jax.ShapeDtypeStruct((replicas, dcp, part, *scale_cache.shape[1:]), jnp.float32),
    )
    call = pl.kernel(
        kernel,
        out_type=out_type if into is None else (),
        mesh=_scalar_mesh(num_cores),
        scratch_types=(pltpu.SMEM(meta.shape, jnp.int32),)
        + ((pltpu.SMEM((num_pages,), jnp.int32), pltpu.SMEM((chunk,), jnp.int32)) if in_kernel else ())
        + (pltpu.SemaphoreType.REGULAR(()),)
        + (dma,) * 6,
        # The caches keep the TensorCore tiling: no relayout copy of the cache.
        compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=True),
        cost_estimate=pl.CostEstimate(
            flops=0,
            transcendentals=0,
            bytes_accessed=moved_bytes,
            remote_bytes_transferred=moved_bytes // 2,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_exchange_sc",
    )
    operands = (meta, *((tables,) if in_kernel else ()), kv_cache, scale_cache)
    if into is None:
        return call(*operands)
    for x, t in zip(into, out_type):
        if (x.shape, x.dtype) != (t.shape, t.dtype):
            raise ValueError(f"buffer {x.shape} {x.dtype} is not {t.shape} {t.dtype}")
    # The buffers enter as refs the kernel writes: aliased in place.
    refs = tuple(jax.new_ref(x) for x in into)
    call(*operands, *refs)
    return tuple(r[...] for r in refs)
