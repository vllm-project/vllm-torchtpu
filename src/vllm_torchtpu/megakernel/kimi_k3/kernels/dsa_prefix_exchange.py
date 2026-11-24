# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kimi-K3.1's sparse MLA prefill latents by selection
(``KernelConfig.dsa_prefill_exchange``): each rank receives only the cached
latents its own rows selected, not every rank's prefix pages.

A rank's rows select (``dsa_prefill_select.select_words``, own rows) and
their arena words OR into the rank's *need* words (``capacity / 32``: bit ``c
% 32`` of word ``c // 32`` for arena column ``c``), which every rank
all-gathers. Arena columns run in ``(sequence, rank)`` runs of whole 512-token
pages (``prefill_megakernel.prefix_page_order``), each held by its rank, so
every rank knows from the need words what it sends and receives:

* a receiver's table holds its needed arena tokens in arena order, each run's
  share padded to :data:`ALIGN` rows (``plan``: ``dest``); a needed arena
  column ``c`` is table row ``prefix[c // 32] + popcount(need[c // 32] &
  ((1 << c % 32) - 1))``;
* a sender copies its own pages to token rows (:func:`local_rows`), lists for
  every receiver and sequence the rows of its run that receiver needs on the
  SparseCore (:func:`send_rows`), gathers them into one send buffer, and
  copies each receiver's share into its table (:func:`exchange`).

Every move copies the pool's FP8 bytes, the table's rows are in arena order and
the sparse attention's compaction keeps its own order of each row's keys
(``mla_sparse_prefill.sparse_core_table_rows`` with ``prefix``), so the
attention reads the same keys in the same order as from the all-gathered
pages: the same bits.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.megakernel.kimi_k3.kernels import token_table

ALIGN = 32  # rows a run's share is padded to: whole FP8 row tiles for the copies
CHUNK = 32  # arena columns a need word covers
SC_LANES = 16
SPAN = 2048  # need words a SparseCore copy brings in
BIG = 1024  # rows of the exchange's repeated copy; smaller shares in power-of-two copies down to ALIGN
COLLECTIVE = 52
SPMEM_WORDS = 1 << 21  # a SparseCore's SPMEM in int32 words, shared by its vector subcores' scratch


def popcount(x):
    """Per-lane population count of int32 ``x`` (shifts and masks only)."""
    x = x - (jax.lax.shift_right_logical(x, 1) & 0x55555555)
    x = (x & 0x33333333) + (jax.lax.shift_right_logical(x, 2) & 0x33333333)
    x = (x + jax.lax.shift_right_logical(x, 4)) & 0x0F0F0F0F
    x = x + jax.lax.shift_right_logical(x, 8)
    x = x + jax.lax.shift_right_logical(x, 16)
    return x & 0x3F


def _gathered(need, used, axis_name):
    """Every rank's ``need`` (``[ranks, A]``), all-gathered over the
    smallest of ``A / 16 .. A`` words that holds the ``used`` ones (the
    rest zero)."""
    arena = need.shape[0]
    sizes = [arena >> k for k in (4, 3, 2, 1, 0) if arena >> k >= SPAN or k == 0]

    def branch(size):
        def gather(need):
            return jnp.pad(jax.lax.all_gather(need[:size], axis_name), ((0, 0), (0, arena - size)))

        return gather

    index = sum((used > size).astype(jnp.int32) for size in sizes[:-1])
    return jax.lax.switch(index, [branch(size) for size in sizes], need)


def plan(words, every, spans, *, count: int, capacity: int, page_tokens: int, axis_name: str = "k3_sp"):
    """The exchange's plan, inside ``shard_map``: ``words`` ``[R, W]`` int32
    this rank's rows' selection words as written (arena words first), ``every``
    ``[ranks, 2 count]`` every rank's sequence bases and token counts (in its
    pages), ``spans`` ``[R, 2]`` each row's arena waves of 16 words
    (``mla_sparse_prefill.row_spans``: the attention reads no word outside
    them, which the selection may leave unwritten). Returns a dict: ``need``/``prefix`` ``[capacity / 32]`` int32 this
    rank's need words and table rows (see the module docstring); ``sends``
    ``[ranks, count, 6]`` int32 per receiver and sequence ``(receiver, first need
    word, need words, first local row, send offset, padded rows)``; ``send_plan`` ``[ranks * count * 3]`` ``(send offset, receiver row,
    padded rows)``; ``recv_plan`` ``[ranks * count]`` the padded rows from each
    sender and sequence; ``send_total`` the send buffer's rows in use."""
    arena_words = capacity // CHUNK
    page_words = page_tokens // CHUNK
    pages = capacity // page_tokens
    rank = jax.lax.axis_index(axis_name)
    column = jnp.arange(arena_words, dtype=jnp.int32)[None] // SC_LANES
    read = (column >= spans[:, :1]) & (column < spans[:, 1:])
    need = jax.lax.reduce(jnp.where(read, words[:, :arena_words], 0), jnp.int32(0), jax.lax.bitwise_or, (0,))
    used = (jnp.sum(every[:, count:]) + CHUNK - 1) // CHUNK  # arena words in use
    needs = _gathered(need, used, axis_name)  # [ranks, A]
    ranks = needs.shape[0]
    starts = every[:, :count] // page_tokens  # [ranks, count] local first pages
    sizes = (every[:, count:] // page_tokens).T.reshape(-1)  # runs, sequence-major then rank
    ends = jnp.cumsum(sizes)
    lo = ends - sizes
    counts = popcount(needs).reshape(ranks, pages, page_words).sum(axis=2)  # [ranks, pages]
    cum = jnp.pad(jnp.cumsum(counts, axis=1), ((0, 0), (1, 0)))  # [ranks, pages + 1]
    rows = cum[:, ends] - cum[:, lo]  # [receiver, run]
    padded = (rows + ALIGN - 1) // ALIGN * ALIGN
    dest = jnp.cumsum(padded, axis=1) - padded  # each run's first row in the receiver's table
    # This rank's table rows: the global exclusive word prefix moved to its run's share.
    own = popcount(need)
    excl = jnp.cumsum(own) - own
    page = jnp.arange(pages, dtype=jnp.int32)
    run_of = jnp.minimum(jnp.sum(page[:, None] >= ends[None, :], axis=1), sizes.shape[0] - 1)
    first = dest[rank] - jnp.take(cum[rank], lo)
    hit = run_of[:, None] == jnp.arange(sizes.shape[0], dtype=run_of.dtype)[None, :]
    adjust = jnp.sum(jnp.where(hit, first[None, :], 0), axis=1)
    prefix = excl + jnp.repeat(adjust, page_words)
    # What this rank sends: run (j, rank) to every receiver.
    mine = jnp.arange(count) * ranks + rank  # [count] runs
    sent = padded[:, mine]  # [receiver, count]
    offsets = (jnp.cumsum(sent.reshape(-1)) - sent.reshape(-1)).reshape(ranks, count)
    receiver = jnp.broadcast_to(jnp.arange(ranks, dtype=jnp.int32)[:, None], (ranks, count))
    sends = jnp.stack([
        receiver,
        jnp.broadcast_to(lo[mine] * page_words, (ranks, count)),
        jnp.broadcast_to(sizes[mine] * page_words, (ranks, count)),
        jnp.broadcast_to(starts[rank] * page_tokens, (ranks, count)),
        offsets,
        sent,
    ], axis=2).astype(jnp.int32)
    send_plan = jnp.stack([offsets, dest[:, mine], sent], axis=2).reshape(-1).astype(jnp.int32)
    theirs = jnp.arange(count)[None, :] * ranks + jnp.arange(ranks)[:, None]  # [sender, count] runs
    recv_plan = padded[rank][theirs].reshape(-1).astype(jnp.int32)
    return dict(need=need, prefix=prefix.astype(jnp.int32), needs=needs, sends=sends, send_plan=send_plan,
                recv_plan=recv_plan, send_total=jnp.sum(sent).astype(jnp.int32))


def _local_rows_kernel(ids_ref, pool_hbm, out_hbm, buf, sems, *, flat):
    """This rank's ``ids[0]`` prefix pages as token rows, page ``q`` from row
    ``q * flat``: each page retiled by its read into VMEM slot ``q % 2``, then
    written from there while the next page's read runs."""
    count = ids_ref[0]

    def read(q, slot):
        page = pool_hbm.at[ids_ref[1 + q]].reshape(flat, out_hbm.shape[-1])
        return pltpu.make_async_copy(page, buf.at[slot], sems.at[0, slot])

    def write(q, slot):
        return pltpu.make_async_copy(buf.at[slot], out_hbm.at[pl.ds(q * flat, flat)], sems.at[1, slot])

    @pl.when(count > 0)
    def _():
        read(0, 0).start()

    @pl.loop(0, count)
    def _(q):
        slot = q % 2
        read(q, slot).wait()

        @pl.when(q + 1 < count)
        def _():
            @pl.when(q >= 1)
            def _():
                write(q - 1, 1 - slot).wait()

            read(q + 1, 1 - slot).start()

        write(q, slot).start()

    @pl.when(count >= 2)
    def _():
        write(count - 2, (count - 2) % 2).wait()

    @pl.when(count >= 1)
    def _():
        write(count - 1, (count - 1) % 2).wait()


def local_rows(pool, ids):
    """``[P * page_tokens, lanes]``: this rank's prefix pages (``ids`` ``[1 +
    P]``: the count, then pool page ids) as token rows; rows past the count's
    pages unwritten."""
    flat = pool.shape[-3] * pool.shape[-2]
    return pl.pallas_call(
        functools.partial(_local_rows_kernel, flat=flat),
        out_shape=jax.ShapeDtypeStruct(((ids.shape[0] - 1) * flat, pool.shape[-1]), pool.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(pltpu.VMEM((2, flat, pool.shape[-1]), pool.dtype), pltpu.SemaphoreType.DMA((2, 2))),
        ),
        name="kimi_prefill_prefix_local_rows",
    )(ids.astype(jnp.int32), pool)


def _send_rows_kernel(needs_hbm, items_hbm, out_hbm, words_vmem, out_vmem, item_vmem, *, items: int, arena_words: int,
                      local: int, workers: int, subcores: int, stream: bool):
    """:func:`send_rows` on one vector subcore: whole items (a receiver and a
    sequence), each a run of need words scanned in copies of :data:`SPAN`
    words, every set bit's local row appended (lowest set bit first), padded
    with distinct rows and written at the item's offset in power-of-two
    copies."""
    worker = jax.lax.axis_index("core") * subcores + jax.lax.axis_index("subcore")
    lane = jax.lax.iota(jnp.int32, SC_LANES)

    @pl.loop(0, (items + workers - 1) // workers)
    def wave(w):
        b = w * workers + worker

        @pl.when(b < items)
        def one():
            pltpu.sync_copy(items_hbm.at[pl.ds(b * SC_LANES, SC_LANES)], item_vmem)
            item = item_vmem[...]
            receiver, first_word, size, row0, offset, padded = (item[i] for i in range(6))
            source = receiver * arena_words + first_word

            def block(k, count):
                pltpu.sync_copy(needs_hbm.at[pl.ds(pl.multiple_of(source + k * SPAN, SC_LANES), SPAN)], words_vmem)

                def chunk(i, count):
                    # Word by word, each word's bits in two 16-lane halves: the rows in ascending column order (the
                    # receiver's table order), which the lowest-bit-first waves of the table compaction are not.
                    words = words_vmem[pl.ds(i * SC_LANES, SC_LANES)]
                    for j in range(SC_LANES):
                        word = words[j]
                        first = (k * SPAN + i * SC_LANES + j) * CHUNK

                        def append(count, word=word, first=first):
                            for half in range(2):
                                bits = jax.lax.shift_right_logical(jnp.full((SC_LANES,), word, jnp.int32),
                                                                   lane + half * SC_LANES) & 1
                                live = bits != 0
                                plsc.store_compressed(out_vmem.at[pl.ds(count, SC_LANES)],
                                                      row0 + first + half * SC_LANES + lane, mask=live)
                                count = count + plsc.all_reduce_population_count(live)[0]
                            return count

                        count = jax.lax.cond(word != 0, append, lambda count: count, count)
                    return count

                waves = jnp.minimum(SPAN, size - k * SPAN) // SC_LANES
                return jax.lax.fori_loop(0, waves, chunk, count)

            if not stream:
                count = jax.lax.fori_loop(0, (size + SPAN - 1) // SPAN, block, jnp.int32(0))

                @pl.loop(count // SC_LANES, padded // SC_LANES)
                def fill(k):
                    at = pl.ds(k * SC_LANES, SC_LANES)
                    position = k * SC_LANES + lane
                    out_vmem[at] = jnp.where(position >= count, jnp.minimum(position, local - 1), out_vmem[at])

                size_bit = 1 << (local + ALIGN).bit_length()
                while size_bit >= ALIGN:
                    @pl.when(padded & size_bit != 0)
                    def _(size_bit=size_bit):
                        at = pl.multiple_of(padded & ~(2 * size_bit - 1), ALIGN)
                        pltpu.sync_copy(out_vmem.at[pl.ds(at, size_bit)],
                                        out_hbm.at[pl.ds(pl.multiple_of(offset + at, ALIGN), size_bit)])

                    size_bit //= 2
                return

            # A block appends at most SPAN * CHUNK rows: after each, its whole ALIGN-row groups go out and the rest
            # moves to the front, so the buffer holds one block's rows, not the arena's.
            def write(rows, written):
                size_bit = SPAN * CHUNK
                while size_bit >= ALIGN:
                    @pl.when(rows & size_bit != 0)
                    def _(size_bit=size_bit):
                        at = pl.multiple_of(rows & ~(2 * size_bit - 1), ALIGN)
                        pltpu.sync_copy(out_vmem.at[pl.ds(at, size_bit)],
                                        out_hbm.at[pl.ds(pl.multiple_of(offset + written + at, ALIGN), size_bit)])

                    size_bit //= 2

            def block_out(k, state):
                count, written = state
                count = block(k, count)
                whole = pl.multiple_of(count & ~(ALIGN - 1), ALIGN)
                write(whole, written)

                @pl.when(whole > 0)
                def _():
                    low = out_vmem[pl.ds(whole, SC_LANES)]
                    high = out_vmem[pl.ds(whole + SC_LANES, SC_LANES)]
                    out_vmem[pl.ds(0, SC_LANES)] = low
                    out_vmem[pl.ds(SC_LANES, SC_LANES)] = high

                return count - whole, written + whole

            count, written = jax.lax.fori_loop(0, (size + SPAN - 1) // SPAN, block_out, (jnp.int32(0), jnp.int32(0)))

            @pl.loop(count // SC_LANES, (padded - written) // SC_LANES)
            def tail(k):
                at = pl.ds(k * SC_LANES, SC_LANES)
                position = k * SC_LANES + lane
                out_vmem[at] = jnp.where(position >= count, jnp.minimum(written + position, local - 1), out_vmem[at])

            write(padded - written, written)


def send_rows(needs, sends, *, local: int, out_rows: int):
    """On the SparseCores: ``[out_rows]`` int32, the local token rows
    (:func:`local_rows`) each receiver needs of each of this rank's runs, item
    ``(receiver, sequence)`` (``plan``'s ``sends``) at its send offset in arena
    order, padded to its padded rows with distinct rows below ``local``."""
    ranks, arena_words = needs.shape
    items = sends.shape[0] * sends.shape[1]
    info = pltpu.get_tpu_info().sparse_core
    mesh = plsc.VectorSubcoreMesh(num_cores=info.num_cores, num_subcores=info.num_subcores,
                                  core_axis_name="core", subcore_axis_name="subcore")
    flat_items = jnp.pad(sends.reshape(items, -1), ((0, 0), (0, SC_LANES - sends.shape[-1]))).reshape(-1)
    # A whole arena's rows per subcore fit SPMEM up to about a 1M-token context over 8 ranks; beyond, stream them.
    words = sum(-(-n // 128) * 128 for n in (local + 2 * ALIGN, SPAN, SC_LANES))
    stream = words * info.num_subcores > SPMEM_WORDS
    return pl.kernel(
        functools.partial(_send_rows_kernel, items=items, arena_words=arena_words, local=local,
                          workers=info.num_cores * info.num_subcores, subcores=info.num_subcores, stream=stream),
        out_type=jax.ShapeDtypeStruct((out_rows,), jnp.int32),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, needs_layout_passes=False),
        scratch_types=(pltpu.VMEM((SPAN,), jnp.int32),
                       pltpu.VMEM(((SPAN * CHUNK if stream else local) + 2 * ALIGN,), jnp.int32),
                       pltpu.VMEM((SC_LANES,), jnp.int32)),
        mesh=mesh,
        name="kimi_prefix_send_rows",
    )(jnp.pad(needs.reshape(-1), (0, SPAN)), flat_items)


def _copies(rows, action):
    """``action(at, size)`` for ``rows`` (a multiple of :data:`ALIGN`): copies
    of :data:`BIG` rows, then one of each smaller power of two."""

    @pl.loop(0, rows // BIG)
    def _(i):
        action(i * BIG, BIG)

    size = BIG // 2
    while size >= ALIGN:
        @pl.when(rows & size != 0)
        def _(size=size):
            action(rows & ~(2 * size - 1), size)

        size //= 2


def _exchange_kernel(send_ref, recv_ref, send_hbm, table_hbm, send_sem, recv_sem, local_sem, done, *, count,
                     ranks):
    """Every receiver's share of this rank's runs from the send buffer into
    its table (direct copies), then this rank's shares from every sender."""
    rank = jax.lax.axis_index("k3_sp")
    barrier = pltpu.get_barrier_semaphore()
    for d in range(1, ranks):
        pl.semaphore_signal(barrier, 1, device_id=((rank + d) % ranks,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(barrier, ranks - 1)

    def copy(r, j, at, size, peer=None):
        base = (r * count + j) * 3
        src = send_hbm.at[pl.ds(pl.multiple_of(send_ref[base] + at, ALIGN), size)]
        dst = table_hbm.at[pl.ds(pl.multiple_of(send_ref[base + 1] + at, ALIGN), size)]
        if peer is None:
            return pltpu.make_async_copy(src, dst, local_sem)
        return pltpu.make_async_remote_copy(src, dst, send_sem, recv_sem, device_id=(peer,),
                                           device_id_type=pl.DeviceIdType.MESH)

    def each(r, action):
        for j in range(count):
            _copies(send_ref[(r * count + j) * 3 + 2], functools.partial(action, j))

    each(rank, lambda j, at, size: copy(rank, j, at, size).start())

    @pl.loop(1, ranks)
    def _(d):
        peer = (rank + d) % ranks
        each(peer, lambda j, at, size: copy(peer, j, at, size, peer).start())

    each(rank, lambda j, at, size: copy(rank, j, at, size).wait())

    @pl.loop(1, ranks)
    def _(d):
        peer = (rank + d) % ranks
        each(peer, lambda j, at, size: copy(peer, j, at, size, peer).wait_send())
        sender = (rank - d + ranks) % ranks
        for j in range(count):
            # As many bytes as the sender's copies into this rank: only the shapes count.
            _copies(recv_ref[sender * count + j], lambda at, size: copy(rank, 0, 0, size, rank).wait_recv())

    for d in range(1, ranks):
        pl.semaphore_signal(done, 1, device_id=((rank + d) % ranks,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(done, ranks - 1)


def exchange(send, send_plan, recv_plan, *, count: int, ranks: int, table_rows: int):
    """``[table_rows, lanes]``: this rank's table (rows past its shares
    unwritten), every rank's ``send`` buffer shares copied in (``plan``'s
    ``send_plan``/``recv_plan``), inside ``shard_map`` over ``k3_sp``."""
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_exchange_kernel, count=count, ranks=ranks),
        out_shape=jax.ShapeDtypeStruct((table_rows, send.shape[-1]), send.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm],
            out_specs=hbm,
            scratch_shapes=(pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA,
                            pltpu.SemaphoreType.REGULAR),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE),
        name="kimi_prefill_prefix_exchange",
    )(send_plan, recv_plan, send)


def table_rows(rows: int, topk: int, capacity: int, count: int, ranks: int) -> int:
    """A receiver's table rows before the window's: at most ``rows`` rows'
    ``topk`` selections (or the whole arena), plus each run's padding."""
    return min(capacity, rows * topk) + count * ranks * ALIGN


# The table of every arena row: a receiver that needs every cached latent. Its rows are the arena's (no run padding:
# runs are whole pages), so no rank waits for the selection to send, and the copies can run under it.
PUSH_COLLECTIVE = 53


def arena_pages(every, *, count: int, page_tokens: int, slots: int, axis_name: str = "k3_sp"):
    """``[slots]`` int32: the arena page of each of this rank's local prefix
    pages (``prefill_megakernel.prefix_page_order`` inverted; ``every`` as in
    :func:`plan`), zero past its pages."""
    ranks = every.shape[0]
    rank = jax.lax.axis_index(axis_name)
    starts = every[:, :count] // page_tokens  # [ranks, count] local first pages
    sizes = (every[:, count:] // page_tokens).T.reshape(-1)  # runs, sequence-major then rank
    lo = (jnp.cumsum(sizes) - sizes).reshape(count, ranks).T  # [ranks, count] each run's first arena page
    sizes = sizes.reshape(count, ranks).T
    page = jnp.arange(slots, dtype=jnp.int32)[:, None]
    inside = (page >= starts[rank]) & (page < starts[rank] + sizes[rank])
    return jnp.sum(jnp.where(inside, lo[rank] + page - starts[rank], 0), axis=1).astype(jnp.int32)


def everything(capacity: int):
    """``(need, prefix)`` of the table of every arena row (as :func:`plan`'s):
    arena column ``c`` is table row ``c``."""
    words = capacity // CHUNK
    return jnp.full((words,), -1, jnp.int32), jnp.arange(words, dtype=jnp.int32) * CHUNK


def _push_kernel(pages_ref, ids_ref, dest_ref, pool_hbm, latent_hbm, rope_hbm, send_latent, send_rope, recv_latent,
                 recv_rope, done, *scratch, flat, ranks):
    """:func:`start_push`: this rank's ``pages[rank]`` pool pages (``ids[1:]``)
    to their arena rows (``dest``) of its own token table, through VMEM (one
    page a copy), and from there to every other rank's, left in flight.
    Entry barrier: every rank's table exists; exit handshake: no rank
    signals the next call's barrier early."""
    rank = jax.lax.axis_index("k3_sp")
    barrier = pltpu.get_barrier_semaphore()
    for d in range(1, ranks):
        pl.semaphore_signal(barrier, 1, device_id=((rank + d) % ranks,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(barrier, ranks - 1)

    def page(q):
        return pool_hbm.at[ids_ref[1 + q]].reshape(flat, pool_hbm.shape[-1])

    def row(q):
        return pl.multiple_of(dest_ref[q] * flat, flat)

    def push(q):
        latent = latent_hbm.at[pl.ds(row(q), flat)]
        rope = rope_hbm.at[pl.ds(pl.multiple_of(row(q) // 4, 8), flat // 4)]
        for d in range(1, ranks):
            device = ((rank + d) % ranks,)
            pltpu.make_async_remote_copy(latent, latent, send_latent, recv_latent, device_id=device,
                                         device_id_type=pl.DeviceIdType.MESH).start()
            pltpu.make_async_remote_copy(rope, rope, send_rope, recv_rope, device_id=device,
                                         device_id_type=pl.DeviceIdType.MESH).start()

    token_table.copy_rows(page, pages_ref[rank], row, flat, latent_hbm, rope_hbm, scratch, landed=push)

    for d in range(1, ranks):
        pl.semaphore_signal(done, 1, device_id=((rank + d) % ranks,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(done, ranks - 1)


def _wait_kernel(pages_ref, latent_in, rope_in, send_latent, send_rope, recv_latent, recv_rope, latent_hbm, rope_hbm,
                 *, flat, ranks):
    """:func:`finish_push`: waits for :func:`_push_kernel`'s copies by their
    sizes (a page's latent rows and rope units each)."""
    del latent_in, rope_in  # aliased to the outputs: the copies' source and destination stay alive until here
    rank = jax.lax.axis_index("k3_sp")
    count = pages_ref[rank]
    latent = latent_hbm.at[pl.ds(0, flat)]
    rope = rope_hbm.at[pl.ds(0, flat // 4)]

    @pl.loop(0, count)
    def sent(_):
        for _ in range(1, ranks):
            pltpu.make_async_copy(latent, latent, send_latent).wait()
            pltpu.make_async_copy(rope, rope, send_rope).wait()

    @pl.loop(0, sum(pages_ref[r] for r in range(ranks)) - count)
    def received(_):
        pltpu.make_async_copy(latent, latent, recv_latent).wait()
        pltpu.make_async_copy(rope, rope, recv_rope).wait()


def start_push(pool, ids, every, pages, *, count: int, capacity: int, extra: int):
    """Starts copying every rank's prefix pages into every rank's token
    table of every arena row (``mla_sparse_prefill.token_rows_table``'s
    ``(latent, rope)`` of ``capacity + extra`` rows, :func:`everything`; the
    last ``extra`` rows and those past the arena's unwritten): each rank
    byte-transposes its own pages once, and its copies to the other ranks
    carry the transposed bytes. Returns before they land: the work up to
    :func:`finish_push` runs under them. Inside ``shard_map`` over
    ``k3_sp``; ``pool``/``ids`` this rank's prefix pages, ``every`` as in
    :func:`plan`, ``pages`` ``[ranks]`` the pages each rank sends (the same
    on every rank). Returns the state :func:`finish_push` takes."""
    # The copies outlive this call: the tables and semaphores must reach finish_push as its outputs, uncopied (the
    # tables aliased through it), and nothing between the two may read the tables. Check the compiled HLO after an
    # XLA or layout change.
    page_tokens = pool.shape[-3] * pool.shape[-2]
    ranks = every.shape[0]
    rows = capacity + extra
    if pool.shape[-1] != token_table.LANES or page_tokens % 32 or rows % 32:
        raise ValueError("the push copies whole FP8 row tiles of 640-lane token rows")
    dest = arena_pages(every, count=count, page_tokens=page_tokens, slots=ids.shape[0] - 1)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    semaphore = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    pages = pages.astype(jnp.int32)
    latent, rope, *sems = pl.pallas_call(
        functools.partial(_push_kernel, flat=page_tokens, ranks=ranks),
        out_shape=(jax.ShapeDtypeStruct((rows, 128), jnp.int32), jax.ShapeDtypeStruct((rows // 4, 128), jnp.int32),
                   *(pltpu.SemaphoreType.DMA(()),) * 4),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[hbm],
            out_specs=(hbm, hbm, *(semaphore,) * 4),
            scratch_shapes=(pltpu.SemaphoreType.REGULAR, *token_table.scratch_shapes(page_tokens, pool.dtype)),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=PUSH_COLLECTIVE),
        name="kimi_prefill_prefix_push",
    )(pages, ids.astype(jnp.int32), dest, pool)
    return pages, (latent, rope), tuple(sems)


def finish_push(pool, started):
    """:func:`start_push`'s token table (``started``, from the same
    ``pool``) once its copies have landed."""
    pages, table, sems = started
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    semaphore = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    return pl.pallas_call(
        functools.partial(_wait_kernel, flat=pool.shape[-3] * pool.shape[-2], ranks=pages.shape[0]),
        out_shape=tuple(jax.ShapeDtypeStruct(t.shape, t.dtype) for t in table),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm, *(semaphore,) * 4],
            out_specs=(hbm, hbm),
        ),
        input_output_aliases={1: 0, 2: 1},
        name="kimi_prefill_prefix_push_wait",
    )(pages, *table, *sems)
