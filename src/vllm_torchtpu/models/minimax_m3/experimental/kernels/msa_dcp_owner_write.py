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
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/msa_dcp_owner_write.py
# at 5229322d69 (D tree).
"""A DCP decode step's K/V rows sent only to the rank that stores them, and
written there.

Under DCP a token's K/V rows live only on the rank owning its 128-token
block, yet the decode step all-gathered every rank's K/V rows to every rank
(`msa_dcp_gather`), re-laid them out and wrote the owned ones in a call that
read them back from HBM (`msa_write.write_fp4_runs`). Here a collective call
(`_exchange_call`) sends each 8-token chunk of a rank's rows only to the
ranks owning a token of it, by remote DMA into their VMEM output, beside the
one-shot all-gather of what every rank needs (the index queries, riding query
heads); the write call (`_write_call`) takes the received rows from VMEM and
rotates, quantizes and merges them as `write_fp4_runs` does (the same cache
bytes). Two calls, because XLA copies the aliased operands of a call with a
collective id, and the caches are aliased.

Rank ``r = h * reps + j`` holds KV head ``h`` and sends part ``j`` of the
tokens (``P = T / reps`` rows), as `ops.msa._gather_group_rows` splits them.
A chunk's owners are a bitmask every rank computes from the step's (replicated)
positions and block tables, so senders and receivers agree on every copy.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp_gather,
    msa_fp4,
    msa_write,
)

# Tokens per routed chunk: a u32 sublane tile (one decode request's rows).
CHUNK = 8
# The write's whole bf16 tiles of tokens (`msa_write.fp4_fits`).
TOKEN_ALIGN = 16


def kv_words(k: jax.Array, v: jax.Array) -> jax.Array:
    """bf16 ``k`` / ``v`` ``[P, D]`` as one u32 ``[P, D]``: k's bits high, v's
    low (a token's rows in one 32-bit sublane row)."""
    bits = [lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32) for x in (k, v)]
    return (bits[0] << 16) | bits[1]


def _high(w: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32).astype(
        jnp.bfloat16
    )


def _low(w: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(w << 16, jnp.float32).astype(jnp.bfloat16)


def group_rows(parts: jax.Array, heads: int) -> jax.Array:
    """The gathered parts ``[dcp, T / reps, D]`` (rank ``h * reps + j``: part
    ``j`` of head ``h``) as the group's ``[T, heads, D]``."""
    return parts.reshape(heads, -1, parts.shape[-1]).transpose(1, 0, 2)


def chunk_owners(owner: jax.Array, reps: int) -> jax.Array:
    """int32 ``[reps * C]``: bit ``d`` of entry ``j * C + c`` is set when rank
    ``d`` owns a token of chunk ``c`` of part ``j`` (``owner [T]``, -1: none)."""
    chunks = owner.reshape(reps, -1, CHUNK)
    bits = jnp.where(chunks >= 0, jnp.left_shift(1, jnp.maximum(chunks, 0)), 0)
    return lax.reduce(bits, np.int32(0), lax.bitwise_or, (2,)).reshape(-1)


@functools.cache
def _exchange_call(
    num_tokens: int,
    extra_shapes: tuple,
    extra_dtypes: tuple,
    *,
    axis: str,
    dcp: int,
    reps: int,
    width: int,
    interpret: bool,
):
    """The collective half: scalar prefetch ``meta`` (rank, then the
    `chip_peers` rows when `width`) and the chunk owner masks; in: this rank's
    K/V words ``[P, D]``, the extras; out: the received words ``[dcp, P, D]``
    in VMEM (rank ``s``'s part at ``s``, only the chunks this rank owns are
    written), then each extra's gather ``[dcp, *shape]``. It aliases nothing:
    XLA copies the aliased operands of a call with a collective id, and the
    caches are a GiB each (`_write_call` writes them)."""
    part = num_tokens // reps
    chunks = part // CHUNK
    num_heads = dcp // reps
    n = len(extra_shapes)
    sends_per = 2 * width - 1 if width else dcp

    def device(d):
        return d if interpret else {axis: d}

    def kernel(meta_ref, masks_ref, kvw_hbm, *refs):
        x_in = refs[:n]
        recv = refs[n]
        x_out = refs[n + 1 : 2 * n + 1]
        x_send, x_recv, x_local, kv_send, kv_recv, kv_local = refs[2 * n + 1 :]
        me = meta_ref[0]
        mine = lax.rem(me, reps)  # this rank's part
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id=device(jnp.int32(d)),
                device_id_type=pl.DeviceIdType.MESH,
            )
        if width:
            row = 1 + me * width
            sib = meta_ref[row]
            partners = [meta_ref[row + 1 + k] for k in range(width - 1)]
            sib_row = 1 + sib * width

        def chunk_rows(c):
            return pl.ds(c * CHUNK, CHUNK)

        def kv_send_copy(c, peer):
            rows = chunk_rows(c)
            return pltpu.make_async_remote_copy(
                kvw_hbm.at[rows],
                recv.at[me, rows],
                kv_send.at[0],
                kv_recv.at[me],
                device_id=device(peer),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def kv_local_copy(c):
            rows = chunk_rows(c)
            return pltpu.make_async_copy(
                kvw_hbm.at[rows], recv.at[me, rows], kv_local.at[0]
            )

        def owned_by(mask, d):
            return lax.shift_right_logical(mask, jnp.asarray(d, jnp.int32)) & 1 == 1

        def for_my_sends(fn):
            """``fn(c, peer)`` for every remote copy of this rank's chunks."""
            for c in range(chunks):
                mask = masks_ref[mine * chunks + c]
                for d in range(dcp):
                    pl.when(owned_by(mask, d) & (me != d))(functools.partial(fn, c, d))

        # The extras: `msa_dcp_gather._gather_call`'s one-shot all-gather.
        x_sends = []

        def x_send_copy(i, src_ref, src, slot, peer):
            copy = pltpu.make_async_remote_copy(
                src_ref,
                x_out[i].at[src],
                x_send.at[i * sends_per + slot],
                x_recv.at[i * dcp + src],
                device_id=device(peer),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            x_sends.append(copy)

        def x_wait_recv(i, src):
            block = x_out[i].at[src]
            pltpu.make_async_copy(block, block, x_recv.at[i * dcp + src]).wait_recv()

        pl.semaphore_wait(barrier, dcp)
        # Every rank is inside the call: its outputs are live.
        if width:
            for k, peer in enumerate([*partners, sib]):
                for i in range(n):
                    x_send_copy(i, x_in[i], me, k, peer)
        else:
            for step in range(1, dcp):
                for i in range(n):
                    x_send_copy(i, x_in[i], me, step, lax.rem(me + step, dcp))
        for_my_sends(lambda c, d: kv_send_copy(c, d).start())
        for c in range(chunks):
            pl.when(owned_by(masks_ref[mine * chunks + c], me))(
                lambda c=c: kv_local_copy(c).start()
            )
        x_locals = [
            pltpu.make_async_copy(x_in[i], x_out[i].at[me], x_local.at[i])
            for i in range(n)
        ]
        for copy in x_locals:
            copy.start()
        for copy in x_locals:
            copy.wait()
        if width:
            for k, src in enumerate(partners):
                for i in range(n):
                    x_wait_recv(i, src)
                    x_send_copy(i, x_out[i].at[src], src, width + k, sib)
        # This rank's chunks, from every head's rank of each part.
        for j in range(reps):
            for c in range(chunks):

                @pl.when(owned_by(masks_ref[j * chunks + c], me))
                def _(j=j, c=c):
                    for g in range(num_heads):
                        src = g * reps + j
                        block = recv.at[src, chunk_rows(c)]
                        pl.when(me == src)(lambda c=c: kv_local_copy(c).wait())
                        pl.when(me != src)(
                            lambda block=block, src=src: pltpu.make_async_copy(
                                block, block, kv_recv.at[src]
                            ).wait_recv()
                        )

        if width:
            for src in [sib] + [meta_ref[sib_row + 1 + k] for k in range(width - 1)]:
                for i in range(n):
                    x_wait_recv(i, src)
        else:
            for step in range(1, dcp):
                src = lax.rem(me + dcp - step, dcp)
                for i in range(n):
                    x_wait_recv(i, src)
        for copy in x_sends:
            copy.wait_send()
        for_my_sends(lambda c, d: kv_send_copy(c, d).wait_send())

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[any_spec] * (1 + n),
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] + [any_spec] * n,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((max(1, n * sends_per),)),
                pltpu.SemaphoreType.DMA((max(1, n * dcp),)),
                pltpu.SemaphoreType.DMA((max(1, n),)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((dcp,)),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        out_shape=[jax.ShapeDtypeStruct((dcp, part, msa_write._LANES), jnp.uint32)]
        + [
            jax.ShapeDtypeStruct((dcp, *s), d)
            for s, d in zip(extra_shapes, extra_dtypes)
        ],
        # Every copy started is waited for: no exit check of the semaphores.
        compiler_params=pltpu.CompilerParams(
            collective_id=msa_dcp_gather.COLLECTIVE_ID, disable_semaphore_checks=True
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_owner_exchange",
    )


@functools.cache
def _write_call(
    num_tokens: int,
    cache_shapes: tuple,
    *,
    dcp: int,
    reps: int,
    row0: int,
    max_runs: int,
    interpret: bool,
):
    """The write half: `msa_write.write_fp4_runs` with the K/V rows read from
    `_exchange_call`'s received words (VMEM) instead of HBM. Scalar prefetch:
    the run count; in: the first run pages and the received words (VMEM), the
    run tables and the index keys (HBM), the caches (aliased)."""
    kv_shape, index_shape, scale_shape = cache_shapes
    num_heads = dcp // reps
    rows_per_page = kv_shape[1]
    page_size = rows_per_page * 32 // 4
    head_dim = msa_write._LANES

    def kernel(num_runs_ref, pages_vmem, recv, tables_hbm, ik_hbm, *refs):
        caches = refs[:6]  # aliased inputs, then outputs
        ik_buf, tables, sem = refs[6:9]
        table_copy = pltpu.make_async_copy(tables_hbm, tables, sem.at[0])
        ik_copy = pltpu.make_async_copy(ik_hbm, ik_buf, sem.at[1])

        def prologue():
            table_copy.start()
            ik_copy.start()

        def first_page(i):
            return pages_vmem[...][0, i]

        def stage(staging, lane_window):
            table_copy.wait()
            ik_copy.wait()

            def words(g):  # [T, D], token order
                return jnp.concatenate([recv[g * reps + j] for j in range(reps)], 0)

            heads = [
                load
                for g in range(num_heads)
                for load in (lambda g=g: _high(words(g)), lambda g=g: _low(words(g)))
            ]
            msa_write._stage_fp4(
                staging, lane_window.at[0], page_size, heads, lambda: ik_buf[...], row0
            )

        run_tables = [msa_write._Column(tables, i * max_runs) for i in range(4)]
        msa_write._kernel(
            num_runs_ref,
            *run_tables,
            *caches,
            *refs[9:],
            prologue=prologue,
            stage=stage,
            first_page=first_page,
            specs=specs,
            page_size=page_size,
            num_tokens=num_tokens,
            window=num_tokens,
            has_lanes=True,
        )

    specs = (
        msa_write._RowsSpec(4, 2 * num_heads, rows_per_page, None),
        msa_write._RowsSpec(
            4, 1, msa_fp4.data_rows(index_shape[1]), msa_write._LANES - 1
        ),
        msa_write._ValuesSpec(2 * num_heads, row0),
    )
    buffer_rows = 2 * page_size + num_tokens + 8
    dtypes = (jnp.uint8, jnp.uint8, jnp.float32)
    page_bufs = [
        pltpu.VMEM((msa_write._DEPTH,) + s[1:], d) for s, d in zip(cache_shapes, dtypes)
    ]
    scratch = [
        pltpu.VMEM((num_tokens, head_dim), jnp.bfloat16),
        pltpu.SMEM((4 * max_runs,), jnp.int32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((2 * num_heads, buffer_rows, msa_write._LANES), jnp.uint32),
        pltpu.VMEM((1, buffer_rows, msa_write._LANES), jnp.uint32),
        pltpu.VMEM((1, buffer_rows, msa_write._LANES), jnp.uint32),
        *page_bufs,
        *page_bufs,
        pltpu.SemaphoreType.DMA((msa_write._DEPTH,)),
        pltpu.SemaphoreType.DMA((msa_write._DEPTH,)),
    ]
    vmem_bytes = dcp * (num_tokens // reps) * head_dim * 4 + num_tokens * head_dim * 2
    vmem_bytes += (2 * num_heads + 2) * buffer_rows * msa_write._LANES * 4
    vmem_bytes += 2 * sum(
        msa_write._DEPTH * int(np.prod(s[1:])) * jnp.dtype(d).itemsize
        for s, d in zip(cache_shapes, dtypes)
    )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    first_cache = 1 + 4  # the run count, then the four inputs before the caches
    return tight_vmem.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[vmem_spec, vmem_spec] + [any_spec] * (2 + 3),
            out_specs=[any_spec] * 3,
            scratch_shapes=scratch,
        ),
        out_shape=[jax.ShapeDtypeStruct(s, d) for s, d in zip(cache_shapes, dtypes)],
        input_output_aliases={first_cache + i: i for i in range(3)},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=max(32 << 20, vmem_bytes + (16 << 20)),
        ),
        interpret=interpret,
        name="minimax_m3_msa_dcp_owner_write_runs",
    )


def fits(
    num_tokens: int,
    reps: int,
    kv_rows,
    index_k,
    kv_cache,
    scale_pages,
    row0: int,
    dcp: int,
) -> bool:
    """Whether `owner_write` takes this step: parts of whole chunks of bf16
    ``[k | v]`` rows, and `msa_write.fp4_fits` for the group's
    ``dcp // reps`` heads."""
    if (
        dcp % reps
        or dcp > 31
        or num_tokens % (reps * CHUNK)
        or not msa_fp4.is_fp4(kv_cache)
    ):
        return False
    head_dim = index_k.shape[-1]
    group = jax.ShapeDtypeStruct((num_tokens, dcp // reps, head_dim), kv_rows.dtype)
    return tuple(kv_rows.shape) == (
        num_tokens // reps,
        2 * head_dim,
    ) and msa_write.fp4_fits(kv_cache, scale_pages, row0, group, group, index_k)


SLOT = "dcp_kv_owner_write"


def routes(num_tokens: int) -> bool:
    """Whether a decode step of `num_tokens` takes `owner_write`
    (knob ``dcp_kv_owner_write`` token intervals, read at trace time):
    only steps whose attention runs the 4-bit decode QK in fp8
    (`msa_attention_lse.decode_qk8`), a decode-leg setting."""
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_lse,
        msa_dcp_heads,
    )

    spans = msa_dcp_heads._token_intervals(SLOT, model_plan.value(SLOT))
    return msa_attention_lse.decode_qk8(num_tokens) and any(
        lo <= num_tokens <= hi for lo, hi in spans
    )


def owner_write(
    kv_rows: jax.Array,
    index_k: jax.Array,
    extras: tuple[jax.Array, ...],
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_cache,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    reps: int,
    peers: np.ndarray | None = None,
    interpret: bool = False,
) -> tuple:
    """Inside a ``shard_map`` over `axis`: write the group's K/V rows of the
    step and the index keys ``[T, D]`` into this rank's 4-bit caches as
    `msa_dcp.msa_write_dcp` does over the gathered group K/V, and all-gather
    each of `extras` (``[dcp, *x.shape]``, rank order; `peers` as
    `msa_dcp_gather.all_gather_many`). ``kv_rows [T / reps, 2 * D]``: this
    rank's part of its KV head's ``[k | v]`` rows (`ops.msa._gather_group_rows`'
    split). `scale_cache`: the scale pages or their `msa_fp4.SharedScales`
    view. Returns ``(kv_cache, index_cache, scale_pages, *gathered)``."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa

    num_tokens, head_dim = index_k.shape
    rank = jnp.asarray(rank, jnp.int32).reshape(-1)[0]
    scale_pages, row0 = msa_fp4.split_scales(scale_cache)
    if not fits(num_tokens, reps, kv_rows, index_k, kv_cache, scale_pages, row0, dcp):
        raise ValueError(
            f"owner_write cannot take {kv_rows.shape} {kv_rows.dtype} K/V rows of "
            f"{num_tokens} tokens over {dcp} ranks x {reps} replicas"
        )
    block_size = msa.page_size(kv_cache)
    num_pages = kv_cache.shape[0]
    max_num_seqs = seq_lens.shape[0]
    tables_2d = block_tables.reshape(max_num_seqs, -1)
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    block = pos // block_size
    owner_page = tables_2d[seq_id, block // dcp]
    stored = valid & (owner_page >= 0) & (owner_page < num_pages)
    owner = jnp.where(stored, block % dcp, -1).astype(jnp.int32)
    pages = jnp.where(owner == rank, owner_page, msa._DROPPED_PAGE)
    max_runs = msa_write.max_write_runs(num_tokens, max_num_seqs, block_size)
    num_runs, *run_tables = msa_write.token_runs(
        pages, pos % block_size, num_pages, max_runs
    )
    lanes = -(-max_runs // msa_write._LANES) * msa_write._LANES
    run_pages = jnp.pad(run_tables[0], (0, lanes - max_runs))[None, :]
    words = kv_words(kv_rows[:, :head_dim], kv_rows[:, head_dim:])
    meta = rank.reshape(1)
    width = 0
    if peers is not None:
        width = peers.shape[1]
        meta = jnp.concatenate([meta, jnp.asarray(peers.reshape(-1), jnp.int32)])
    exchange = _exchange_call(
        num_tokens,
        tuple(tuple(x.shape) for x in extras),
        tuple(x.dtype for x in extras),
        axis=axis,
        dcp=dcp,
        reps=reps,
        width=width,
        interpret=interpret,
    )
    recv, *gathered = exchange(meta, chunk_owners(owner, reps), words, *extras)
    write = _write_call(
        num_tokens,
        (kv_cache.shape, index_cache.shape, scale_pages.shape),
        dcp=dcp,
        reps=reps,
        row0=row0,
        max_runs=max_runs,
        interpret=interpret,
    )
    caches = write(
        num_runs[None],
        run_pages,
        recv,
        jnp.concatenate(run_tables),
        index_k,
        kv_cache,
        index_cache,
        scale_pages,
    )
    return (*caches, *gathered)
