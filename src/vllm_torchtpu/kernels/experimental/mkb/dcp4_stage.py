# SPDX-License-Identifier: Apache-2.0
"""The DCP-4 decode attention of a group of several KV heads (c48 / c56
`msa_dcp_heads._dcp_attend`) up to the partials, in one Pallas call per rank.

The served decode step runs, per layer and rank, after the indexer: an XLA
all-gather of the query heads, one of the packed candidates, the candidate
merge kernel (`msa_dcp.merge_head_candidates`), XLA glue for each KV head's
page keys, the work list kernel and the attention kernel
(`msa_attention_lse.msa_sparse_attention_lse_heads`: one call over every KV
head, `TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL`), then the bf16 reduce-scatter of
the partials. This call runs the steps between the indexer and the
reduce-scatter:

1. barrier with the peers; remote DMAs of this rank's query heads and packed
   candidates into every peer's slot ``[rank]`` start at once (the query heads
   first: they do not depend on the indexer);
2. the merge kernel's body over the gathered candidates, each KV head's page
   keys of the selection this rank holds (`msa_dcp._attend_selected`'s
   integer arithmetic) and the work list kernel's body (`_work_list_kernel`);
3. the served attention kernel's body (`msa_attention_lse._kernel`, with the
   served configuration from `msa_attention_lse.decode_heads_parts`: pair,
   table rows, tiles per step), once per step of the served grid in a loop.

The outputs are the attention call's ``(out [G * Hg, T, D], lse [G, T / Bq,
1, Hg * Bq])``: the same bits as the served program's, by construction (the
same bodies on the same tiles); `attend_partials` returns them as
`msa_dcp.msa_attend_dcp` does, for the served reduce-scatter.
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import stacked as stacked_lib
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

DCP = 4
MAX_TOKENS = 512
# Its own barrier semaphore. Id 0 is shared by the TP-wide kernels
# (tp_all_reduce, pair_reduce_scatter, pair_lse_merge, markov_argmax) over all
# 8 ranks, while this call's barrier spans one DCP group (one lane): a rank of
# a lane that already left the stage and signals the next id-0 kernel's
# barrier would count toward the other lane's stage barrier, letting a rank
# start its remote DMAs before a peer entered the call. (3 qar, 5 tp group,
# 7 axis_all_gather.)
_COLLECTIVE_ID = 11
_Q, _CAND = range(2)


STAGE_ENV = "TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS"


def step_rows(num_tokens: int, num_kv: int, num_heads: int) -> int:
    """The rows of one grid step of the served decode attention the stage
    runs (`msa_attention_lse.decode_heads_parts`: its tiles per step), which
    is also the row window of each partial `_exchange_steps` sends."""
    lse = msa_attention_lse
    block_q = msa_attention.SMALL_BATCH_BLOCK_Q
    align = lse._merged_store_rows(block_q, DCP * num_heads // num_kv, jnp.bfloat16)
    return lse._tiles_per_step(num_tokens // block_q, block_q, align) * block_q


def eligible(
    num_tokens: int, max_tokens: int, *, dcp: int, scale_cache, num_kv: int,
    num_heads: int,
) -> bool:
    """Whether a DCP-attention step of `num_tokens` rows (`num_heads` query
    heads a rank) takes the stage: DCP 4, 4-bit caches, whole 8-row tiles, at
    most ``min(max_tokens, MAX_TOKENS)`` rows, under the decode configuration
    it reuses (one call over the KV heads with the work list kernel; ``pair``
    only with ``rows``: the stage streams the table rows, it holds no SMEM
    table), and an even number of tiles a grid step (16-row partial
    windows): a workaround for an observed hang, not a proven cause. At T48
    (3 tiles a step, 24-row windows) the call never returned on tpu7x
    (cases_dcp4 mkb_idx), while T16-T384 at 2 or 4 tiles a step ran. Steps
    with an odd tile count (T8, 24, 40, 56, ...) keep the unfused path too."""
    lse = msa_attention_lse
    tiles = num_tokens // msa_attention.SMALL_BATCH_BLOCK_Q
    return (
        dcp == DCP
        and scale_cache is not None
        and 0 < num_tokens <= min(max_tokens, MAX_TOKENS)
        and num_tokens % msa_attention.SMALL_BATCH_BLOCK_Q == 0
        and lse._env_flag(lse.ONE_CALL_ENV)
        and lse._env_flag(lse.WORK_LIST_KERNEL_ENV)
        # The one-call body over several KV heads (`_one_call_heads`).
        and num_kv > 1
        and num_kv * tiles <= lse._WORK_KERNEL_MAX_TILES
        and (not lse.decode_pair() or lse.decode_pair_rows())
        and step_rows(num_tokens, num_kv, num_heads) % 16 == 0
    )


def _merge_body(num_tokens: int):
    """The candidate merge kernel `msa_dcp.merge_head_candidates` runs on
    `num_tokens` rows, its row block and the rows padded to whole blocks
    (zeros, as there)."""
    block_t = min(msa_dcp._MERGE_BLOCK_TOKENS, -(-num_tokens // 8) * 8)
    padded = -(-num_tokens // block_t) * block_t
    if block_t % msa_dcp._TRANSPOSED_ROWS == 0:
        return msa_dcp._merge_kernel_t, block_t, padded
    return msa_dcp._merge_kernel, block_t, padded


def _block(ref, block_shape, index):
    """``ref``'s block ``index`` (in units of `block_shape`; None = a squeezed
    dimension) as a view, as a BlockSpec gives the body."""
    idx = []
    for size, i in zip(block_shape, index):
        if size is None:
            idx.append(i)
        elif isinstance(i, int):
            idx.append(pl.ds(i * size, size))
        else:
            idx.append(pl.ds(pl.multiple_of(i * size, size), size))
    return ref.at[tuple(idx)]


# Scratch entries (merge) a peer writes or signals: q_all, cand_all, the q / cand send / recv semaphores, the partials'
# and LSEs' landing buffers and their semaphores. A parent that runs the stage's entry round itself (pre "bar") holds
# them across that round (stage.Given), so they are live before any peer's copy.
REMOTE_SCRATCH = (0, 1, 9, 10, 12, 13, 16, 17)
PRE_KNOBS = frozenset({"bar", "q"})


def start_q(me, q_ref, q_all, send_sem, recv_sem, *, axis, dcp, interpret, local=False):
    """Step 1's query-head copies: this rank's rotated heads q_ref [Hl, T, D] into every peer's slot ``[me]`` of
    q_all and its own slot (the body with pre "q" skips them; a parent issues them earlier, after the rotation, so
    they land under the indexer). The same copies, semaphores and bytes as the body's."""
    num_heads = q_ref.shape[0]
    mine = pl.ds(pl.multiple_of(me * num_heads, num_heads), num_heads)
    for k in range(1, dcp):
        peer = me if local else jax.lax.rem(me + k, dcp)
        msa_dcp_fused._remote(q_ref, q_all.at[mine], send_sem.at[_Q, k], recv_sem.at[_Q, k], axis, peer,
                              interpret).start()
    q_all[mine] = q_ref[...]


def _body(*refs, axis, dcp, topk, num_kv, parts, merge, interpret, local=False,
          barrier_sem=None, pre=frozenset()):
    """The stage body (refs as `_call` hands them). `barrier_sem`: a parent
    kernel's own REGULAR semaphore for the entry barrier (MKB: barrier counts
    are fungible, so a stage must not share the call's barrier semaphore
    with another collective), None = the call's barrier semaphore. `axis`:
    a mesh axis name, or a callable DCP index -> device id
    (`msa_dcp_fused._device`; `lane_axis` under the 1-D TP mesh).
    `pre` (MKB parents, same bits): "bar" the parent ran this stage's entry
    round (one lane round that also covers its KV gather, with the
    REMOTE_SCRATCH entries held across it); "q" the parent already issued
    the query-head copies (start_q) — the body keeps their waits."""
    attn = parts.attn
    g_ = num_kv
    (rank_ref,), refs = refs[:1], refs[1:]
    if merge:
        # Inputs (+ hadamard), the merged output and the attention's (VMEM
        # outputs: Mosaic lays a scratch out in tiles its 8-row stores do
        # not prove aligned), then the exchange buffers.
        ins_, (had_ref, merged_ref), refs = refs[:8], refs[8:10], refs[10:]
        (out_ref, lse_ref), refs = refs[:2], refs[2:]
        common, refs = refs[:12], refs[12:]
        xchg, scratch = refs[:6], refs[6:]
        refs = (*ins_, out_ref, lse_ref, *common, *scratch)
    else:
        xchg = had_ref = merged_ref = None
    (
        q_ref,  # [Hl, T, D] this rank's rotated query heads, head-major
        cand_ref,  # [T, G * 2 * topk] f32 packed candidates
        local_page_ref,  # [T, 1]
        local_limit_ref,  # [T, 1]
        base_ref,  # [T, 1] seq_id * pages_per_seq, -1 for padding rows
        table_ref,  # the flat page table (HBM)
        kv_hbm_ref,
        scale_hbm_ref,
        out_ref,  # [G * Hg, T, D]
        lse_ref,  # [G, tiles, 1, Hg * Bq]
        q_all,  # [dcp Hl, T, D]
        cand_all,  # [dcp, T, G * 2 * topk]
        sel_ref,  # [T, G * topk] i32
        selected_ref,  # [G, T, topk] i32 this rank's page keys
        rows_ref,  # [G * tiles, Bq * topk] i32
        work_v,  # [1, L] i32
        work_s,  # SMEM [L]
        heads_s,  # SMEM [2]
        offset_s,  # SMEM [1]
        send_sem,  # DMA [2, dcp]
        recv_sem,  # DMA [2, dcp]
        local_sem,  # DMA [1]
    ), scratch = refs[:22], refs[22:]
    num_tokens = q_ref.shape[1]
    num_heads = q_ref.shape[0]  # Hl
    block_q = parts.block_q
    me = rank_ref[0]
    shift = dcp.bit_length() - 1
    peers = range(1, dcp)

    def peer(k):
        # `local` (bench only): every copy to this rank itself, the same
        # copies with no communication (the outputs are not the stage's).
        return me if local else jax.lax.rem(me + k, dcp)

    def remote(src, dst, kind, k):
        return msa_dcp_fused._remote(
            src, dst, send_sem.at[kind, k], recv_sem.at[kind, k], axis, peer(k),
            interpret,
        )

    # 1. Every rank is in the call; its query heads go out first.
    assert not pre - PRE_KNOBS and ("q" not in pre or "bar" in pre), pre
    if not interpret and not local and "bar" not in pre:
        barrier = barrier_sem if barrier_sem is not None else pltpu.get_barrier_semaphore()
        for k in peers:
            pl.semaphore_signal(
                barrier, inc=1,
                device_id=msa_dcp_fused._device(axis, peer(k), interpret),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, dcp - 1)
    mine = pl.ds(pl.multiple_of(me * num_heads, num_heads), num_heads)
    if "q" not in pre:
        for k in peers:
            remote(q_ref, q_all.at[mine], _Q, k).start()
    own_rows = pl.ds(0, num_tokens)
    for k in peers:
        remote(cand_ref, cand_all.at[me, own_rows], _CAND, k).start()
    # Under the gathers: this rank's own slots and the call's scalars.
    if "q" not in pre:
        q_all[mine] = q_ref[...]
    cand_all[me, own_rows] = cand_ref[...]
    merge_kernel, merge_rows, merge_padded = _merge_body(num_tokens)
    if merge_padded > num_tokens:
        cand_all[:, num_tokens:] = jnp.zeros(
            (dcp, merge_padded - num_tokens, cand_all.shape[2]), cand_all.dtype
        )
    heads_s[0] = jnp.int32(0)
    heads_s[1] = jnp.int32(0)
    offset_s[0] = jnp.int32(0)
    for k in peers:
        msa_dcp_fused._wait(cand_all.at[0, own_rows], recv_sem.at[_CAND, k])

    # 2. The selection, this rank's page keys of it, the work list.
    for i in range(merge_padded // merge_rows):
        blk = pl.ds(i * merge_rows, merge_rows)
        merge_kernel(cand_all.at[:, blk], sel_ref.at[blk], topk=topk)
    base = base_ref[...]
    for h in range(g_):
        sel = sel_ref[:num_tokens, h * topk : (h + 1) * topk]
        own = (sel >= 0) & ((sel & (dcp - 1)) == me) & (base >= 0)
        selected_ref[h] = jnp.where(own, base + (sel >> shift), -1)
    tiles = num_tokens // block_q
    for h in range(g_):
        for t in range(num_tokens):
            tile, slot = divmod(t, block_q)
            rows_ref[h * tiles + tile : h * tiles + tile + 1,
                     slot * topk : (slot + 1) * topk] = selected_ref[h, t : t + 1, :]
    msa_attention_lse._work_list_kernel(
        rows_ref, work_v, block_q=block_q, pages_per_step=parts.pages_per_step,
        tiles_per_step=parts.tiles_per_step, offsets=parts.offsets,
    )
    copy = pltpu.make_async_copy(work_v.at[0], work_s, local_sem.at[0])
    copy.start()
    for k in peers:
        msa_dcp_fused._wait(q_all.at[pl.ds(0, num_heads)], recv_sem.at[_Q, k])
    copy.wait()

    # 3. The served attention body, step by step of its grid.
    prefetch = (work_s, *(() if attn.table_rows else (table_ref,)), heads_s, offset_s)
    ins = (q_all, selected_ref, local_page_ref, local_limit_ref)
    hbm = ((table_ref,) if attn.table_rows else ()) + (kv_hbm_ref, scale_hbm_ref)

    def step(b, carry):
        views = [
            _block(r, shape, imap(b, *prefetch))
            for r, shape, imap in zip(ins, attn.block_shapes, attn.index_maps)
        ]
        outs = [
            _block(r, shape, imap(b, *prefetch))
            for r, shape, imap in zip((out_ref, lse_ref), attn.out_blocks, attn.out_maps)
        ]
        attn.kern(*prefetch, *views, *hbm, *outs, *scratch,
                  grid_step=(b, attn.num_steps))
        return carry

    if not merge:
        jax.lax.fori_loop(0, attn.num_steps, step, 0)
    else:
        _exchange_steps(
            step, me, out_ref, lse_ref, xchg, axis=axis, dcp=dcp, num_kv=g_,
            num_heads=num_heads, parts=parts, interpret=interpret, local=local,
        )
    for k in peers:
        msa_dcp_fused._wait(q_ref, send_sem.at[_Q, k])
        msa_dcp_fused._wait(cand_ref, send_sem.at[_CAND, k])
    if merge:
        _merge(me, xchg, had_ref, merged_ref, dcp=dcp, num_kv=g_,
               num_heads=num_heads, parts=parts, num_tokens=num_tokens)


def _exchange_steps(step, me, out_ref, lse_ref, xchg, *, axis, dcp, num_kv,
                    num_heads, parts, interpret, local=False):
    """The attention steps head group by head group; after each step its
    partial of every rank's heads (``[Hl, tps * Bq, D]``) and its LSE block go
    to that rank's slot ``[me]`` (remote DMAs under the next steps), so only
    the last step's copies are exposed."""
    parts_recv, lse_recv, _, _, xsend, xrecv = xchg
    attn = parts.attn
    group = out_ref.shape[0] // num_kv  # Hg
    per_group = group // num_heads  # ranks per head group
    steps = attn.num_steps // num_kv  # steps per head group
    tps = parts.tiles_per_step
    rows = tps * parts.block_q
    for g in range(num_kv):

        def run(j, carry, g=g):
            step(g * steps + j, carry)
            tok = pl.ds(pl.multiple_of(j * rows, rows), rows)
            tiles = pl.ds(pl.multiple_of(j * tps, tps), tps)
            lsrc = lse_ref.at[g, tiles]
            if interpret:
                # The interpreter delivers a remote copy as a permutation
                # (one sender per receiver): rank me + k gets its heads'
                # block, or (outside head group g) a block into the junk
                # slot ``dcp``. The same transfers to the owners as below.
                sends = []
                for k in range(dcp):
                    dst_rank = jax.lax.rem(me + k, dcp)
                    ours = dst_rank // per_group == g
                    slot = jnp.where(ours, me, dcp)
                    first = jnp.where(
                        ours, g * group + (dst_rank % per_group) * num_heads, 0
                    )
                    sends.append((dst_rank, first, slot))
            else:
                # Every rank's copies to the owners (its own block too, to
                # itself): one program for the peers.
                sends = [
                    (g * per_group + jj, g * group + jj * num_heads, me)
                    for jj in range(per_group)
                ]
            for dst_rank, first, slot in sends:
                src = out_ref.at[pl.ds(first, num_heads), tok]
                for a, b_, x in (
                    (src, parts_recv.at[slot, :, tok], 0),
                    (lsrc, lse_recv.at[slot, tiles], 1),
                ):
                    msa_dcp_fused._remote(
                        a, b_, xsend.at[x], xrecv.at[x], axis,
                        me if local else dst_rank, interpret,
                    ).start()

            return carry

        jax.lax.fori_loop(0, steps, run, 0)
    # Every rank sent each rank one chunk per step of its head group.
    chunk = parts_recv.at[0, :, pl.ds(0, rows)]
    lchunk = lse_recv.at[0, pl.ds(0, tps)]
    for _ in range(dcp * (num_kv if interpret else 1) * steps):
        msa_dcp_fused._wait(chunk, xsend.at[0])
        msa_dcp_fused._wait(lchunk, xsend.at[1])
        msa_dcp_fused._wait(chunk, xrecv.at[0])
        msa_dcp_fused._wait(lchunk, xrecv.at[1])


def _merge(me, xchg, had_ref, merged_ref, *, dcp, num_kv, num_heads, parts,
           num_tokens):
    """`msa_dcp_heads._merge_partials_a2a` after its all-to-all: every rank's
    LSE of this rank's heads token-major, then `msa_dcp.merge_partials`'
    body (f32 weights and sum, unrotate) into ``[T, Hl * D]``."""
    parts_recv, lse_recv, lse_h, lse_t, _, _ = xchg
    block_q = parts.block_q
    tiles = num_tokens // block_q
    group = lse_recv.shape[-1] // block_q  # Hg
    per_group = group // num_heads
    slot = jax.lax.rem(me, per_group)  # this rank's head block in its group
    lse_h[...] = jnp.zeros(lse_h.shape, jnp.float32)
    for t in range(tiles):
        blk = lse_recv[:dcp, t, 0, :]  # [dcp, Hg * Bq]
        for h in range(num_heads):
            val = None
            for jj in range(per_group):
                c = (jj * num_heads + h) * block_q
                v = blk[:, c : c + block_q]
                val = v if val is None else jnp.where(slot == jj, v, val)
            lse_h[:, h, t * block_q : (t + 1) * block_q] = val
    for r in range(dcp):
        lse_t[r] = lse_h[r].T[:num_tokens]
    msa_dcp._merge_partials_kernel(
        lse_t, parts_recv.at[pl.ds(0, dcp)], had_ref, merged_ref, rotated=True
    )


def attend_partials(
    rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu_q_lens,
    *, axis, dcp, sm_scale, topk, interpret=False,
):
    """The served decode program's ``msa_dcp.msa_attend_dcp(all_gather(q),
    ..., all_gather(candidates))`` in one call, inside a ``shard_map`` over
    `axis` (DCP 4, 4-bit caches): this rank's rotated query heads ``q [T, Hl,
    D]`` and packed ``candidates [T, G * 2 * topk]`` -> ``(out [G * Hg, T, D],
    lse [G * Hg, T] f32)``, the partials the served reduce-scatter merges."""
    return _call(
        rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables,
        cu_q_lens, axis=axis, dcp=dcp, sm_scale=sm_scale, topk=topk,
        merge=False, interpret=interpret,
    )


def attend_merged(
    rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu_q_lens,
    *, axis, dcp, sm_scale, topk, interpret=False, q_head_major=False, local=False,
    layer=None, scale_share=1,
):
    """`attend_partials` through the merge: this rank's heads' attention
    output, unrotated, ``[T, Hl, D]``, as `msa_dcp_heads._merge_partials_a2a`
    gives it from the partials (f32 weights and sum; the served bf16
    reduce-scatter differs in the last bits). The partials and LSEs go to
    their ranks step by step under the attention. `q_head_major`: ``q`` is
    ``[Hl, T, D]`` (`msa_fp4.rotate_queries_head_major`). `local` (bench
    only, TPU): every copy goes to this rank itself (the same copies with no
    communication; wrong outputs), for the stage's exposed communication.
    `layer` (int or traced int32; TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK):
    `kv_cache` is the ``[L, ...]`` layer stack and `scale_cache` (or its
    `msa_fp4.SharedScales` view) the ``[L / scale_share, ...]`` scale stack,
    read in place at row `layer` (scales ``layer // scale_share``; the layer
    is the call's last scalar prefetch, `stacked.layer_kernel`)."""
    return _call(
        rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables,
        cu_q_lens, axis=axis, dcp=dcp, sm_scale=sm_scale, topk=topk,
        merge=True, interpret=interpret, q_head_major=q_head_major, local=local,
        layer=layer, scale_share=scale_share,
    )


_MIB = 1 << 20
# Mosaic's own scratch, and the (8, 128) tile padding of the narrow buffers
# (the [T, 1] operands, LSEs, candidates), on top of their logical bytes.
_VMEM_HEADROOM = 8 * _MIB


def _vmem_limit(scratch_shapes, vmem_operands) -> int:
    """The call's VMEM limit: 32 MiB, the limit of the unfused attention call
    it replaces (`tight_vmem`'s smallest candidate) and of the fused DCP
    calls, or 48 MiB when its VMEM scratch and operands with
    `_VMEM_HEADROOM` need more. VMEM a call reserves and does not use is
    taken from the program around it (`tight_vmem`)."""
    need = sum(
        math.prod(r.shape) * jnp.dtype(r.dtype).itemsize
        for r in scratch_shapes
        if getattr(r, "memory_space", None) == pltpu.VMEM
    ) + sum(math.prod(a.shape) * jnp.dtype(a.dtype).itemsize for a in vmem_operands)
    need += _VMEM_HEADROOM
    for limit in (32 * _MIB, 48 * _MIB):
        if need <= limit:
            return limit
    raise ValueError(f"the DCP-4 stage needs {need / _MIB:.1f} MiB of VMEM")


def step_operands(
    rank, seq_lens, block_tables, cu_q_lens, *, num_tokens, kv_cache, dcp=DCP
):
    """The layer-invariant XLA operands `_call` builds for a step of
    `num_tokens` rows: ``(local_page, local_limit, base, table)``, the first
    three ``i32[T]`` (the call takes them as ``[T, 1]``), `table` the flat
    `page_table.prefetch` table (`stage_table` gives the call's operand).
    `rank`: ``i32[1]`` (`msa_dcp.rank_array`). `kv_cache`: its shape only
    (page size, page count). The MKB step prologue (`mkb.prologue`, DCP 4)
    builds them with this function, once per step."""
    block_size = msa.page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.reshape(max_num_seqs, -1).shape[1]
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    own_block = pos // block_size
    local_page = jnp.where(
        valid & (own_block % dcp == rank[0]),
        seq_id * pages_per_seq + own_block // dcp,
        -1,
    )
    local_limit = pos % block_size + 1
    base = jnp.where(valid, seq_id * pages_per_seq, -1)
    table = page_table_lib.prefetch(block_tables, kv_cache.shape[0])
    return local_page, local_limit, base, table


def stage_table(table):
    """The table operand `_call` hands its pallas_call: the attention's own
    (`decode_heads_parts(...).attn.operands[4]`, padded to whole
    `_TABLE_ROW`-word rows) when it streams the table rows, else `table`.
    The stage's attention has no page cache and `eligible` requires
    ``pair => rows``, so it streams rows unless a packed table is short of a
    whole row (`msa_attention_lse._heads_impl` table_rows)."""
    row = msa_attention_lse._TABLE_ROW
    rows_short = table.shape[0] % row
    if not rows_short or page_table_lib.is_packed(table):
        return table
    return jnp.pad(table, (0, row - rows_short))


class lane_axis:  # noqa: N801
    """Callable axis for `_body` (and the MKB KV gather) under the 1-D TP
    mesh: DCP index d -> the device id of DCP rank d in this rank's lane,
    ``dcp * (tp // dcp) + d`` (the served ``(lane, dcp)`` layout: lane =
    TP rank // dcp, dcp rank = TP rank % dcp). The TP rank comes from
    ``lax.axis_index(tp_axis)``, or from `me_ref` (an SMEM ref the parent
    sets) where the CPU interpreter has no mesh axis inside the kernel."""

    def __init__(self, tp_axis, dcp=DCP):
        self.tp_axis = tp_axis
        self.dcp = dcp
        self.me_ref = None

    def __call__(self, dcp_index, interpret):
        me = self.me_ref[0] if self.me_ref is not None else jax.lax.axis_index(self.tp_axis)
        dev = me - jax.lax.rem(me, self.dcp) + dcp_index
        return dev if interpret else (dev,)


class StageParts(NamedTuple):
    """`stage_parts`: the stage body for a parent kernel (MKB `stage.run`)
    or its own pallas_call (`_call`). ``kern(rank_smem, *inputs, *outputs,
    *scratch)``: inputs q ``[Hl, T, D]`` head-major, candidates ``[T, G * 2
    * topk]`` f32, local_page / local_limit / base ``i32[T, 1]`` (VMEM), the
    table, kv and scale pages (HBM), and with `merge` the hadamard ``bf16[D,
    D]`` (VMEM); outputs (VMEM) with `merge` the merged ``[T, Hl * D]``,
    then the attention's out / lse (`out_shape`)."""

    kern: object
    in_vmem: tuple  # per input: True = VMEM, False = HBM / ANY
    out_shape: tuple
    scratch: tuple
    parts: object  # msa_attention_lse.DecodeParts
    num_kv: int
    vmem_bytes: int


def stage_parts(
    num_tokens, num_heads, head_dim, dtype, kv_cache, scale_cache, table, width,
    *, axis, dcp, sm_scale, topk, merge, interpret, local=False, barrier_sem=None, pre=frozenset(),
):
    """The stage's body, operand kinds, outputs and scratch for a step of
    `num_tokens` rows. `pre`: _body's (MKB parents; same bits). `kv_cache` / `scale_cache` (its row0 view) / `table`:
    the arrays (or tracers) the call reads; only their shapes reach the
    body. `width`: the candidates' columns."""
    if dcp != DCP:
        raise ValueError(f"the DCP-4 stage takes dcp={DCP}, got {dcp}")
    if scale_cache is None:
        raise ValueError("the DCP-4 stage takes 4-bit caches")
    num_kv = width // (2 * topk)
    group_heads = dcp * num_heads
    if num_tokens % msa_attention.SMALL_BATCH_BLOCK_Q or num_tokens > MAX_TOKENS:
        raise ValueError(f"{num_tokens} rows")
    # The served decode configuration (`msa_dcp._attend_selected`).
    decode_opt = (
        msa_attention_lse.decode_opt()
        if num_tokens >= msa_dcp._DECODE_OPT_MIN_TOKENS
        else {}
    )
    q_hm = jnp.zeros((group_heads, num_tokens, head_dim), dtype)
    sel_hint = jnp.zeros((num_tokens, num_kv, topk), jnp.int32)
    tok = jnp.zeros((num_tokens,), jnp.int32)
    parts = msa_attention_lse.decode_heads_parts(
        q_hm, kv_cache, sel_hint, tok, tok, table,
        sm_scale=sm_scale,
        block_q=msa_attention.SMALL_BATCH_BLOCK_Q,
        pages_per_step=decode_opt.get(
            "pages_per_step", msa_dcp._SMALL_BATCH_PAGES_PER_STEP
        ),
        scale_cache=scale_cache,
        step_widths=decode_opt.get("step_widths", msa_dcp.DECODE_STEP_WIDTHS),
        q_head_major=True,
        interpret=interpret,
    )
    tiles = num_tokens // parts.block_q
    merge_padded = _merge_body(num_tokens)[2]
    group = group_heads // num_kv  # Hg
    if merge and group % num_heads:
        raise ValueError(f"{group} heads per KV head, {num_heads} per rank")
    padded = -(-num_tokens // 128) * 128
    xchg = [
        # Slot ``dcp``: the interpreter's junk slot (`_exchange_steps`).
        pltpu.VMEM((dcp + interpret, num_heads, num_tokens, head_dim), dtype),
        pltpu.VMEM((dcp + interpret, tiles, 1, group * parts.block_q), jnp.float32),
        pltpu.VMEM((dcp, num_heads, padded), jnp.float32),
        pltpu.VMEM((dcp, num_tokens, num_heads), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ] if merge else []
    scratch = (
        pltpu.VMEM((group_heads, num_tokens, head_dim), dtype),
        pltpu.VMEM((dcp, merge_padded, width), jnp.float32),
        pltpu.VMEM((merge_padded, num_kv * topk), jnp.int32),
        pltpu.VMEM((num_kv, num_tokens, topk), jnp.int32),
        pltpu.VMEM((num_kv * tiles, parts.block_q * topk), jnp.int32),
        pltpu.VMEM((1, parts.work_length), jnp.int32),
        pltpu.SMEM((parts.work_length,), jnp.int32),
        pltpu.SMEM((2,), jnp.int32),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA((2, dcp)),
        pltpu.SemaphoreType.DMA((2, dcp)),
        pltpu.SemaphoreType.DMA((1,)),
        *xchg,
        *parts.attn.scratch,
    )
    out_shape = (
        [jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), dtype)] * merge
        + list(parts.attn.out_shape)
    )
    kern = functools.partial(
        _body, axis=axis, dcp=dcp, topk=topk, num_kv=num_kv, parts=parts,
        merge=merge, interpret=interpret, local=local, barrier_sem=barrier_sem,
        pre=frozenset(pre),
    )

    def nbytes(shapes):
        n = 0
        for x in shapes:
            if isinstance(x, (jax.ShapeDtypeStruct,)) or (
                hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, pltpu.SemaphoreType)
            ):
                try:
                    n += int(np.prod(x.shape)) * jnp.dtype(x.dtype).itemsize
                except TypeError:
                    pass
        return n

    vmem = nbytes(scratch) + nbytes(out_shape)
    return StageParts(
        kern=kern,
        in_vmem=(True,) * 5 + (False,) * 3 + ((True,) if merge else ()),
        out_shape=tuple(out_shape),
        scratch=scratch,
        parts=parts,
        num_kv=num_kv,
        vmem_bytes=vmem,
    )


def _call(
    rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu_q_lens,
    *, axis, dcp, sm_scale, topk, merge, interpret, q_head_major=False,
    local=False, layer=None, scale_share=1,
):
    if q_head_major:
        num_heads, num_tokens, head_dim = q.shape
    else:
        num_tokens, num_heads, head_dim = q.shape
    rank = msa_dcp.rank_array(rank)
    kv_in, sc_in = kv_cache, msa_fp4.pages_of(scale_cache)
    if layer is not None:
        # Layer stacks: every shape below is a layer's; the call reads the
        # stacks' rows in place (no XLA slice: it would copy the stack).
        if kv_cache.ndim != 5 or sc_in is None or sc_in.ndim != 4:
            raise ValueError(
                "layer=: kv [L, pages, rows, 4, W] / scales [L / share, pages, R, S] "
                f"stacks, got {kv_cache.shape} / {None if sc_in is None else sc_in.shape}"
            )
        kv_cache = stacked_lib.layer_view(kv_cache)
        scale_cache = msa_fp4.like(scale_cache, stacked_lib.layer_view(sc_in))
    local_page, local_limit, base, table = step_operands(
        rank, seq_lens, block_tables, cu_q_lens, num_tokens=num_tokens,
        kv_cache=kv_cache, dcp=dcp,
    )
    sp = stage_parts(
        num_tokens, num_heads, head_dim, q.dtype, kv_cache, scale_cache, table,
        candidates.shape[1], axis=axis, dcp=dcp, sm_scale=sm_scale, topk=topk,
        merge=merge, interpret=interpret, local=local,
    )
    parts = sp.parts
    attn = parts.attn
    kern, layer_sp = sp.kern, ()
    if layer is not None:
        # Inputs 6 / 7 (after the rank): the kv and scale stacks.
        kern = stacked_lib.layer_kernel(kern, 1, (6, 7), {7: scale_share})
        layer_sp = (stacked_lib.layer_index(layer),)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1 + len(layer_sp),
        grid=(1,),
        in_specs=[vmem if v else hbm for v in sp.in_vmem],
        out_specs=[vmem] * len(sp.out_shape),
        scratch_shapes=list(sp.scratch),
    )
    hadamard = (jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16),) if merge else ()
    vmem_operands = [
        q, candidates, local_page, local_limit, base, *hadamard, *sp.out_shape
    ]
    result = pl.pallas_call(
        kern,
        grid_spec=grid_spec,
        out_shape=list(sp.out_shape),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID,
            vmem_limit_bytes=_vmem_limit(list(sp.scratch), vmem_operands),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
        name="minimax_m3_mkb_dcp4_attend",
    )(
        rank,
        *layer_sp,
        q if q_head_major else q.transpose(1, 0, 2),
        candidates,
        local_page[:, None],
        local_limit[:, None],
        base[:, None],
        # The attention's own table operand (padded to whole rows).
        stage_table(table) if attn.table_rows else table,
        kv_in,
        # The attention's own scale cache operand (the split scales' pages).
        sc_in,
        *hadamard,
    )
    if merge:
        return result[0].reshape(num_tokens, num_heads, head_dim)
    return msa_attention_lse._finish(tuple(result), num_tokens, parts.block_q, True)


def served_partials(
    rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu_q_lens,
    *, axis, dcp, sm_scale, topk, interpret=False,
):
    """The served program `attend_partials` replaces (`msa_dcp_heads._dcp_attend`
    up to the merge): the reference of its tests."""
    rank = msa_dcp.rank_array(rank)[0]
    q_all = jax.lax.all_gather(q, axis, axis=1, tiled=True)
    cand_all = jax.lax.all_gather(candidates, axis, axis=0)
    return msa_dcp.msa_attend_dcp(
        q_all, kv_cache, cand_all, seq_lens, block_tables, cu_q_lens,
        sm_scale=sm_scale, topk=topk, rank=rank, dcp=dcp,
        scale_cache=scale_cache, interpret=interpret,
    )


def served_merged(
    rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu_q_lens,
    *, axis, dcp, sm_scale, topk, interpret=False, rs=False,
):
    """`served_partials` and the merge `attend_merged` matches bit for bit
    (`msa_dcp_heads._merge_partials_a2a`); `rs`: the served bf16
    reduce-scatter merge instead (differs in the last bits)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

    out, lse = served_partials(
        rank, q, kv_cache, scale_cache, candidates, seq_lens, block_tables,
        cu_q_lens, axis=axis, dcp=dcp, sm_scale=sm_scale, topk=topk,
        interpret=interpret,
    )
    if rs:
        return msa_dcp_heads.merge_partials(
            out, lse, axis, rs_out_precision=True, interpret=interpret
        )
    return msa_dcp_heads._merge_partials_a2a(out, lse, axis, interpret=interpret)
