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
"""The DCP attention of a small decode step over several KV heads in one
Pallas call per rank (`msa_dcp_heads._dcp_attend`, DCP 4).

On decode-only steps `msa_dcp_heads._dcp_attend` runs an all-gather of the
query heads, an all-gather of the packed candidates, the candidate merge,
the work list and sparse attention of each KV head, and the partial merge
(two all-to-alls plus `msa_dcp.merge_partials`, or an LSE all-gather and a
reduce-scatter). At 8-256 decode rows the collectives are latency bound
(~2 ms of a 13 ms c64 DCP-4 step over 57 layers at 32 rows).

`fused_attend_and_merge` runs the same chain in one call per rank, inside a
``shard_map`` over the DCP group (the `msa_dcp_fused` DCP-2 call, extended
to ``dcp`` ranks and ``G`` KV heads):

1. barrier with the ``dcp - 1`` peers, then remote DMAs of this rank's
   query heads and packed candidates into every peer's VMEM slot
   ``[rank]`` (and local copies), so each rank holds the group's
   ``[dcp * Hl, T, D]`` heads and ``[dcp, T, G * 2 * topk]`` candidates;
2. the candidate merge of each KV head (`msa_dcp._merge_kernel[_t]`, the
   kernel `msa_dcp.merge_head_candidates` runs at ``dcp * topk >= 64``),
   this rank's page keys of the selected blocks, and each head's decode work
   list (`msa_attention_lse._work_list_kernel`) in VMEM, copied to SMEM;
3. per KV head, the sparse attention as `msa_attention_lse._kernel` itself
   (the served kernel's body over every tile of the step);
4. remote DMAs of head block ``d`` of the partial (and every LSE) to rank
   ``d``, then the LSE merge of this rank's heads in rank order with
   `msa_dcp._merge_partials_kernel`'s f32 arithmetic and the inverse
   rotation of 4-bit caches.

The output is bitwise equal to `msa_dcp_heads._dcp_attend(...,
merge_a2a=True)` (the all-to-all merge,
TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS). The default bf16
reduce-scatter merge rounds each weighted partial to bf16 before the sum,
so against it the last bits differ.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

FUSED_ENV = "TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS"
# The barrier semaphore (shared with the DCP-2 call and the exchange
# kernels: every use waits for data its peers send after their barrier).
_COLLECTIVE_ID = msa_dcp_fused._COLLECTIVE_ID
_BLOCK_Q = msa_dcp_fused._BLOCK_Q
DCP = 4
MAX_TOKENS = 256
# The call's VMEM is ~24 MB at 256 rows (`vmem_bytes`).
_VMEM_LIMIT_BYTES = 32 * 1024 * 1024
# The kinds of exchanged buffers (rows of the DMA semaphores).
_Q, _CAND, _PART, _LSE = range(4)


def eligible(num_tokens: int, max_tokens: int, *, dcp: int) -> bool:
    """Whether a decode-only step of `num_tokens` rows takes the fused call
    (DCP 4, whole 8-row tiles, at most `max_tokens` rows; the default
    decode group options: wide groups need no
    TPU_MINIMAX_M3_MSA_DECODE_OPT, no step takes its ``pair`` loop)."""
    return (
        dcp == DCP
        and 0 < num_tokens <= min(max_tokens, MAX_TOKENS)
        and num_tokens % _BLOCK_Q == 0
        and not msa_attention_lse.decode_pair()
        and (
            num_tokens < msa_dcp._DECODE_OPT_MIN_TOKENS
            or not msa_attention_lse.decode_opt()
        )
    )


def _merge_kernel(num_tokens: int):
    """The candidate merge kernel `msa_dcp.merge_head_candidates` picks for a
    one-block step of `num_tokens` rows (the same selection either way)."""
    if num_tokens % msa_dcp._TRANSPOSED_ROWS == 0:
        return msa_dcp._merge_kernel_t
    return msa_dcp._merge_kernel


# Every ref the attention body (`msa_attention_lse._kernel`) reads is a whole
# scratch buffer of its own, as in `msa_dcp_fused`. The first version kept the
# KV heads' work lists as rows of one [G, L] SMEM buffer (filled by DMA, read
# through row views) and was wrong on TPU past the first 8-row tile at 32-128
# rows (j-05ec1cd9; T = 8, L = 512, was right; the CPU interpreter is right at
# every T). The Mosaic probe of that pattern (`scripts/bench_dcp4_fused_decode.py
# --probe`, j-2db1de7a) reads 256 of 256 words wrong at L = 896, while views of
# VMEM buffers read and write right.


def _body(*refs, axis, dcp, sm_scale, topk, num_kv, gathered, interpret, scale_row0=0):
    g_ = num_kv
    (rank_ref, page_table_ref, tile_offset_ref), refs = refs[:3], refs[3:]
    head_refs, refs = refs[:g_], refs[g_:]  # [2] (h, h): cache-row KV head, block
    (
        (
            q_ref,  # [Hl, T, D] rotated query heads ([dcp Hl, T, D] when gathered)
            cand_ref,  # [T, G * 2 * topk] f32 this rank's packed candidates
            local_page_ref,  # [T, 1] page key of each token's own block here, -1 none
            local_limit_ref,  # [T, 1] visible slots of that page
            base_ref,  # [T, 1] seq_id * pages_per_seq, -1 for padding tokens
            kv_hbm_ref,  # the KV cache, HBM
            scale_hbm_ref,  # its scale pages, HBM
            hadamard_ref,  # [D, D] bf16
            o_ref,  # out [T, Hl * D]
            q_all,  # [dcp Hl, T, D] (unused when gathered)
            cand_all,  # [dcp, T, G * 2 * topk] f32
            sel_ref,  # [T, G * topk] i32 merged selection
        ),
        refs,
    ) = refs[:12], refs[12:]

    def take():
        nonlocal refs
        out, refs = refs[:g_], refs[g_:]
        return out

    keys_h = take()  # [T, topk] i32 this rank's page keys of KV head h
    rows_h = take()  # [tiles, Bq * topk] i32 the keys per tile
    work_v_h = take()  # [1, L] i32
    work_s_h = take()  # SMEM [1, L] i32
    q_h = take()  # [Hg, T, D] KV head h's query heads
    part_h = take()  # [Hg, T, D] f32 their partials (unrounded)
    lse_h = take()  # [1, tiles, 1, Hg * Bq] f32 their lse
    recv_lse_h = take()  # [dcp, 1, tiles, 1, Hg * Bq] f32 rank r's lse of head h
    (
        part_o,  # [dcp Hl, T, D] f32 every group head's partial
        recv_o,  # [dcp, Hl, T, D] f32 rank r's partial of this rank's heads
        m_ref,
        l_ref,
        acc_ref,
        buf_ref,
        sem_ref,
        scale_buf_ref,
        scale_sem_ref,
        send_sem,  # DMA [4, dcp]: kind, peer offset
        recv_sem,  # DMA [4, dcp]
        local_sem,  # DMA [3 G + 1]: head copies, work lists, own blocks
    ) = refs
    num_tokens, head_dim = q_ref.shape[1:]
    num_heads = o_ref.shape[1] // head_dim  # Hl
    q_per_kv = dcp * num_heads // g_  # Hg
    tiles, groups_per_tile, offsets, _ = msa_dcp_fused._layout(num_tokens, topk)
    pages_per_step = msa_dcp._SMALL_BATCH_PAGES_PER_STEP
    max_groups = tiles * groups_per_tile
    union_len = max_groups * pages_per_step
    me = rank_ref[0]
    shift = dcp.bit_length() - 1
    peers = range(1, dcp)  # offsets: peer (me + k) % dcp

    def peer(k):
        return jax.lax.rem(me + k, dcp)

    def remote(src, dst, kind, k):
        return msa_dcp_fused._remote(
            src,
            dst,
            send_sem.at[kind, k],
            recv_sem.at[kind, k],
            axis,
            peer(k),
            interpret,
        )

    def local_copies(pairs, first_sem):
        copies = [
            pltpu.make_async_copy(src, dst, local_sem.at[first_sem + i])
            for i, (src, dst) in enumerate(pairs)
        ]
        for c in copies:
            c.start()
        return copies

    # 1. Every rank is in the call (its scratch is live); exchange the query
    # heads and the candidates.
    if not interpret:  # the CPU interpreter runs the ranks in lockstep
        barrier = pltpu.get_barrier_semaphore()
        for k in peers:
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={axis: peer(k)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, dcp - 1)
    mine_heads = pl.ds(pl.multiple_of(me * num_heads, num_heads), num_heads)
    if not gathered:
        for k in peers:
            remote(q_ref, q_all.at[mine_heads], _Q, k).start()
    for k in peers:
        remote(cand_ref, cand_all.at[me], _CAND, k).start()
    if not gathered:
        q_all[mine_heads] = q_ref[...]
    cand_all[me] = cand_ref[...]
    for k in peers:
        if not gathered:
            msa_dcp_fused._wait(q_all.at[pl.ds(0, num_heads)], recv_sem.at[_Q, k])
        msa_dcp_fused._wait(cand_all.at[0], recv_sem.at[_CAND, k])
    # KV head h's query heads into a buffer of their own (local DMAs).
    q_src = q_ref if gathered else q_all
    q_copies = local_copies(
        [(q_src.at[pl.ds(h * q_per_kv, q_per_kv)], q_h[h]) for h in range(g_)], 0
    )

    # 2. Each KV head's global selection, this rank's page keys of it (as
    # `msa_dcp._attend_selected`), and its work list.
    _merge_kernel(num_tokens)(cand_all, sel_ref, topk=topk)
    base = base_ref[...]
    for h in range(g_):
        sel = sel_ref[:, h * topk : (h + 1) * topk]
        mine = (sel >= 0) & ((sel & (dcp - 1)) == me) & (base >= 0)
        keys_h[h][...] = jnp.where(mine, base + (sel >> shift), -1)
        for t in range(num_tokens):
            tile, slot = divmod(t, _BLOCK_Q)
            rows_h[h][tile : tile + 1, slot * topk : (slot + 1) * topk] = keys_h[h][
                t : t + 1, :
            ]
        msa_attention_lse._work_list_kernel(
            rows_h[h],
            work_v_h[h],
            block_q=_BLOCK_Q,
            pages_per_step=pages_per_step,
            tiles_per_step=tiles,
            offsets=offsets,
        )
    for c in local_copies([(work_v_h[h], work_s_h[h]) for h in range(g_)], g_):
        c.wait()
    for c in q_copies:
        c.wait()

    # 3. The served attention body per KV head, over all the step's tiles in
    # one grid step (`msa_attention_lse.msa_sparse_attention_lse_heads`: KV
    # head h attends query heads [h * Hg, (h + 1) * Hg) with scale-page rows
    # row0 + 2h, row0 + 2h + 1).
    precision = msa_attention_lse.max_free_levers() | msa_attention_lse.k1_levers()
    for h in range(g_):
        work = work_s_h[h].at[0]
        msa_attention_lse._kernel(
            work.at[pl.ds(offsets[0], union_len)],
            work.at[pl.ds(offsets[1], max_groups)],
            work.at[pl.ds(offsets[2], max_groups)],
            page_table_ref,
            head_refs[h],
            tile_offset_ref,
            q_h[h],
            keys_h[h],
            local_page_ref,
            local_limit_ref,
            kv_hbm_ref,
            scale_hbm_ref,
            part_h[h],
            lse_h[h],
            m_ref,
            l_ref,
            acc_ref,
            buf_ref,
            sem_ref,
            scale_buf_ref,
            scale_sem_ref,
            sm_scale=sm_scale,
            fp4_rows="head" if scale_row0 == 0 else ("head", scale_row0),
            block_start_ref=work.at[pl.ds(offsets[3], 2)],
            tiles_per_step=tiles,
            groups_per_tile=groups_per_tile,
            transposed=False,
            # The unfused decode call's groups (`msa_dcp._attend_selected`:
            # `DECODE_STEP_WIDTHS`, carried groups at the full width), so the
            # fused call stays bitwise to it.
            step_widths=msa_dcp.DECODE_STEP_WIDTHS,
            carry_full_width=True,
            pages_per_step=pages_per_step,
            precision=precision,
        )

    # 4. The group's partials in one buffer (local DMAs), then head block d of
    # them and every LSE to rank d's slot [me].
    for c in local_copies(
        [(part_h[h], part_o.at[pl.ds(h * q_per_kv, q_per_kv)]) for h in range(g_)],
        0,
    ):
        c.wait()
    for k in peers:
        theirs = pl.ds(pl.multiple_of(peer(k) * num_heads, num_heads), num_heads)
        remote(part_o.at[theirs], recv_o.at[me], _PART, k).start()
        for h in range(g_):
            remote(lse_h[h], recv_lse_h[h].at[me], _LSE, k).start()
    own = local_copies(
        [(part_o.at[mine_heads], recv_o.at[me])]
        + [(lse_h[h], recv_lse_h[h].at[me]) for h in range(g_)],
        2 * g_,
    )
    for c in own:
        c.wait()
    for k in peers:
        msa_dcp_fused._wait(recv_o.at[0], recv_sem.at[_PART, k])
        for h in range(g_):
            msa_dcp_fused._wait(recv_lse_h[h].at[0], recv_sem.at[_LSE, k])

    # The LSE merge (`msa_dcp._merge_partials_kernel`), ranks in order. A
    # tile's lse row is lane-dense over its KV head's query heads (lane
    # j * Bq + t for query head h * Hg + j); this rank's heads are KV head
    # me * Hl // Hg, lanes from (me * Hl % Hg) * Bq.
    lanes = num_heads * _BLOCK_Q
    kv_head = me * num_heads // q_per_kv
    block = me * num_heads % q_per_kv // num_heads
    lse_rows = []
    for r in range(dcp):
        full = recv_lse_h[0][r, 0, :, 0, :]  # [tiles, Hg Bq]
        for h in range(1, g_):
            full = jnp.where(kv_head == h, recv_lse_h[h][r, 0, :, 0, :], full)
        own_lse = full[:, :lanes]
        for j in range(1, q_per_kv // num_heads):
            own_lse = jnp.where(
                block == j, full[:, j * lanes : (j + 1) * lanes], own_lse
            )
        lse_rows.append(own_lse)  # [tiles, Hl Bq]
    lse = jnp.stack(lse_rows)  # [dcp, tiles, Hl Bq]
    peak = jnp.max(lse, axis=0)
    peak = jnp.where(jnp.isinf(peak), 0.0, peak)
    total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
    weight = jnp.exp(lse - total[None])
    weight = jnp.where(weight > 0, weight, 0.0)
    rows = max(8, -(-tiles // 8) * 8)
    weights = []
    for r in range(dcp):
        w = weight[r]
        if rows > tiles:
            w = jnp.concatenate([w, jnp.zeros((rows - tiles, lanes), w.dtype)], axis=0)
        weights.append(w.T)  # [Hl Bq, rows]: row h * Bq + t, column tile
    for h in range(num_heads):
        merged = None
        for r in range(dcp):
            col = jnp.concatenate(
                [
                    weights[r][h * _BLOCK_Q : (h + 1) * _BLOCK_Q, j : j + 1]
                    for j in range(tiles)
                ],
                axis=0,
            )  # [T, 1]
            w = jnp.broadcast_to(col, (num_tokens, head_dim))
            part = recv_o[r, h].astype(o_ref.dtype).astype(jnp.float32)
            term = part * w
            merged = term if merged is None else merged + term
        merged = merged.astype(o_ref.dtype)
        # back from the rotated basis
        merged = jnp.dot(merged, hadamard_ref[...], preferred_element_type=jnp.float32)
        merged = (merged * (1.0 / head_dim)).astype(o_ref.dtype)
        o_ref[:, h * head_dim : (h + 1) * head_dim] = merged
    for k in peers:
        if not gathered:
            msa_dcp_fused._wait(q_ref, send_sem.at[_Q, k])
        msa_dcp_fused._wait(cand_ref, send_sem.at[_CAND, k])
        msa_dcp_fused._wait(recv_o.at[0], send_sem.at[_PART, k])
        for h in range(g_):
            msa_dcp_fused._wait(lse_h[h], send_sem.at[_LSE, k])


def vmem_bytes(
    num_tokens: int,
    *,
    num_heads: int = 8,
    kv_heads: int = 2,
    head_dim: int = 128,
    topk: int = 16,
    dcp: int = DCP,
    rows_per_page: int = 16,
    packing: int = 4,
    scale_rows: int = 8,
    scale_lanes: int = 128,
) -> int:
    """Rough VMEM of the call (inputs, output and scratch; (8, 128)-tile
    padding) at a step of `num_tokens` rows with 4-bit caches."""

    def tile(*shape, itemsize=4):
        *major, sub, lane = shape
        n = itemsize
        for x in major:
            n *= x
        return n * (-(-sub // 8) * 8) * (-(-lane // 128) * 128)

    t, hl, d = num_tokens, num_heads, head_dim
    tiles, _, _, length = msa_dcp_fused._layout(t, topk)
    pps = msa_dcp._SMALL_BATCH_PAGES_PER_STEP
    gh = dcp * hl
    hg = gh // kv_heads
    width = kv_heads * 2 * topk
    ring = 1 + msa_attention_lse._FP4_PREFETCH
    rows = hg * _BLOCK_Q
    return sum(
        [
            tile(hl, t, d, itemsize=2),  # q
            tile(t, width),  # candidates
            3 * tile(t, 1),  # local page, limit, base
            tile(d, d, itemsize=2),  # hadamard
            tile(t, hl * d, itemsize=2),  # out
            2 * tile(gh, t, d, itemsize=2),  # q_all, per-head query heads
            tile(dcp, t, width),
            tile(t, kv_heads * topk),
            tile(kv_heads, t, topk),
            tile(kv_heads, tiles, _BLOCK_Q * topk),
            tile(kv_heads, 1, length),
            2 * tile(gh, t, d),  # part_o, per-head partials
            tile(kv_heads, tiles, 1, rows),
            tile(dcp, hl, t, d),  # recv_o
            tile(dcp, kv_heads, tiles, 1, rows),
            2 * tile(rows, 1) + tile(rows, d),
            tile(ring, pps, 1, rows_per_page, packing, 2 * d, itemsize=1),
            tile(ring, pps, 1, scale_rows, scale_lanes),
        ]
    )


def fused_attend_and_merge(
    rank: jax.Array,
    q: jax.Array,
    kv_cache: jax.Array,
    scale_cache,
    candidates: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    axis: str,
    dcp: int,
    sm_scale: float,
    topk: int,
    q_gathered: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """`msa_dcp_heads._dcp_attend(..., merge_a2a=True)` in one Pallas call:
    the same arguments inside a ``shard_map`` over `axis` (DCP 4, 4-bit
    caches), this rank's rotated query heads ``q [T, Hl, D]`` (with
    `q_gathered`, the group's unrotated ``[T, dcp * Hl, D]``) and packed
    ``candidates [T, G * 2 * topk]`` -> its heads' merged, unrotated output
    ``[T, Hl, D]``, bitwise equal to the unfused program's."""
    if dcp != DCP or dcp & (dcp - 1):
        raise ValueError(f"the fused DCP-4 attention takes dcp={DCP}, got {dcp}")
    if scale_cache is None:
        raise ValueError("the fused DCP-4 attention takes 4-bit caches")
    num_tokens, q_heads, head_dim = q.shape
    if q_gathered:
        num_heads = q_heads // dcp
        q_in = msa_fp4.rotate_queries(q).transpose(1, 0, 2)  # [dcp Hl, T, D]
    else:
        num_heads = q_heads
        q_in = q.transpose(1, 0, 2)  # [Hl, T, D]
    if num_tokens % _BLOCK_Q or num_tokens > MAX_TOKENS:
        raise ValueError(
            f"{num_tokens} rows: need a multiple of {_BLOCK_Q} up to {MAX_TOKENS}"
        )
    width = candidates.shape[1]
    num_kv = width // (2 * topk)
    group_heads = dcp * num_heads
    if width % (2 * topk) or group_heads % num_kv:
        raise ValueError(f"candidates {candidates.shape} for top-{topk}")
    q_per_kv = group_heads // num_kv
    if q_per_kv % num_heads:
        raise ValueError(
            f"{num_heads} query heads per rank straddle KV heads of {q_per_kv}"
        )
    scale_cache, scale_row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    if msa_attention_lse._check_rows(kv_cache, head_dim) < num_kv:
        raise ValueError(f"cache rows {kv_cache.shape} miss KV heads of {num_kv}")
    if scale_cache.shape[1] < scale_row0 + 2 * num_kv:
        raise ValueError(f"scale pages {scale_cache.shape} miss K/V rows")
    rank = msa_dcp.rank_array(rank)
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
    tiles, _, _, length = msa_dcp_fused._layout(num_tokens, topk)
    pages_per_step = msa_dcp._SMALL_BATCH_PAGES_PER_STEP
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    rows = q_per_kv * _BLOCK_Q
    ring = 1 + msa_attention_lse._FP4_PREFETCH
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    q_all_shape = (8, 128) if q_gathered else (group_heads, num_tokens, head_dim)
    per_head = lambda shape: [pltpu.VMEM(shape, jnp.int32)] * num_kv  # noqa: E731
    local_sems = 3 * num_kv + 1
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3 + num_kv,
        grid=(1,),
        in_specs=[vmem] * 5 + [hbm, hbm, vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM(q_all_shape, q.dtype),
            pltpu.VMEM((dcp, num_tokens, width), jnp.float32),
            pltpu.VMEM((num_tokens, num_kv * topk), jnp.int32),
            # per KV head: keys, keys per tile, work list (VMEM, SMEM),
            # query heads, f32 partials (rounded where the unfused path
            # stores them), lse, every rank's lse
            *per_head((num_tokens, topk)),
            *per_head((tiles, _BLOCK_Q * topk)),
            *per_head((1, length)),
            *[pltpu.SMEM((1, length), jnp.int32)] * num_kv,
            *[pltpu.VMEM((q_per_kv, num_tokens, head_dim), q.dtype)] * num_kv,
            *[pltpu.VMEM((q_per_kv, num_tokens, head_dim), jnp.float32)] * num_kv,
            *[pltpu.VMEM((1, tiles, 1, rows), jnp.float32)] * num_kv,
            *[pltpu.VMEM((dcp, 1, tiles, 1, rows), jnp.float32)] * num_kv,
            pltpu.VMEM((group_heads, num_tokens, head_dim), jnp.float32),
            pltpu.VMEM((dcp, num_heads, num_tokens, head_dim), jnp.float32),
            # m, l, acc and the page ring of `msa_attention_lse._attention_call`
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, head_dim), jnp.float32),
            pltpu.VMEM(
                (ring, pages_per_step, 1, rows_per_page, packing, row_width),
                kv_cache.dtype,
            ),
            pltpu.SemaphoreType.DMA((ring, 1)),
            pltpu.VMEM((ring, pages_per_step, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.SemaphoreType.DMA((ring, 1)),
            pltpu.SemaphoreType.DMA((4, dcp)),
            pltpu.SemaphoreType.DMA((4, dcp)),
            pltpu.SemaphoreType.DMA((local_sems,)),
        ],
    )
    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16)
    out = tight_vmem.pallas_call(
        functools.partial(
            _body,
            axis=axis,
            dcp=dcp,
            sm_scale=sm_scale,
            topk=topk,
            num_kv=num_kv,
            gathered=q_gathered,
            interpret=interpret,
            **({"scale_row0": scale_row0} if scale_row0 else {}),
        ),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), q.dtype),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=msa_dcp_fused._INTERPRET if interpret else False,
        name="minimax_m3_msa_dcp4_fused_decode",
    )(
        rank,
        page_table_lib.prefetch(block_tables, kv_cache.shape[0]),
        jnp.zeros((1,), jnp.int32),
        *(jnp.full((2,), h, jnp.int32) for h in range(num_kv)),
        q_in,
        candidates.astype(jnp.float32),
        local_page[:, None],
        local_limit[:, None],
        base[:, None],
        kv_cache,
        scale_cache,
        hadamard,
    )
    return out.reshape(num_tokens, num_heads, head_dim)
