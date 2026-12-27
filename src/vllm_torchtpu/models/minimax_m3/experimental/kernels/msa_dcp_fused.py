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
"""The attention half of a small DCP-2 decode step in one Pallas call.

`msa_dcp.attend_and_merge` over one KV head (c4 / c16 decode, fp8 caches;
also 4-bit caches) runs as
~25 XLA ops and 4 Pallas calls per layer: collective permutes of the query
heads and the candidates with their dynamic-update-slice glue, the candidate
merge (two compare-reduce fusions), the work-list kernel, the sparse
attention kernel, the permute of the partials (bitcasts, slices, an update)
and the LSE merge kernel. At 8-32 decode rows every one of them is latency
bound: a fixed launch and pipeline cost on a few vregs or a few KB.

`fused_attend_and_merge` runs the same chain in one call per rank, inside a
``shard_map`` over the DCP pair:

1. barrier with the partner, then remote DMAs of this rank's query heads
   and packed candidates into the partner's VMEM (and local copies of its
   own), so both ranks hold the group's ``[2 * Hl, T, D]`` heads and
   ``[2, T, 2 * topk]`` candidates;
2. the candidate merge (`msa_dcp._merge_kernel`: the same selection as
   `msa_dcp.merge_candidates`), this rank's page keys of the selected blocks,
   and the decode work list (`msa_attention_lse._work_list_kernel`) in VMEM,
   copied to SMEM;
3. the sparse attention as `msa_attention_lse._kernel` itself (the served
   kernel's body, called over every tile of the step at once), its first
   groups' page copies started as soon as the work list is in SMEM, ahead
   of the wait for the partner's query heads (a Shared layer's work list
   comes from HBM: its copy runs under the barrier);
4. remote DMAs of the partner's heads' partial and LSE into its VMEM, one
   per tile as soon as the tile is done (under the later tiles' attention),
   and the LSE merge (plus, 4-bit, the inverse rotation) of this rank's heads
   (`msa_dcp._merge_partials_kernel`'s arithmetic, in the same order).

Every arithmetic step is the unfused path's, so the output is bitwise equal
(selection and work list are integer; the attention body is shared; the
merge repeats `merge_partials`' f32 ops element by element).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)

FUSED_SLOT = "dcp_fused_decode_max_tokens"
# dcp_fused_decode_opt ("+" / "," separated; empty = off, the
# default), read when a program is traced:
#   rows: the page table stays out of SMEM (no scalar prefetch of the whole
#     table, ~8.5 us a call at 512 KiB). With an int32 table whose rows are
#     a multiple of 128 entries (served) the call copies each tile's table
#     row into VMEM and looks up its pages once (`_IDS_MAX_PAGES_PER_SEQ`);
#     otherwise, and for a tile of two requests' rows, each page group
#     copies its table rows into an SMEM ring a group ahead
#     (`msa_attention_lse._kernel`'s `table_rows`, as the streamed unfused
#     calls do).
#   pair: one-group tiles run two at a time (`msa_attention_lse._pair_loop`,
#     a ring of 4 group slots); with "rows" its table rows stream too.
#   mt: the candidate merge runs transposed (slots on sublanes, tokens on
#     lanes), its picks ranked at once (`msa_dcp._merge_kernel_rank_t`): the
#     same picks in the same order.
#   rls: 4-bit pages read through their u32 words (`msa_attention_lse.k16_levers`
#     "rls": no relayout of the page rows) in the attention body.
#   one: 4-bit max-free calls run one step body per width for one-group and
#     carried groups (K16 "one"): half the bodies, and the last group of a
#     tile of several runs at its own width instead of the full one.
#   (rls + one, 4-bit max-free, served-like unions of 9-35 pages a tile, kernel
#   bench on one core: -0.3..-10% a call at T16..128.)
# The same pages into the same slots and the same per-tile softmax: bitwise.
#   pv1: the attention body's p @ v runs one dot a page, chained in the MXU
#     result buffer (K16 "pv1": 16 fewer pops and adds a page). Now the
#     lever of every 4-bit max-free decode body with msa_decode_pv1, fused
#     or not (`msa_attention_lse.decode_precision`); the item is a no-op.
#   g32: groups of `_G32_PAGES` pages, at widths `_G32_WIDTHS` below: a tile
#     whose union holds 25-32 pages runs one group, not a full 24-page group
#     and a second one. Widths 16 / 24 below 32 pages: a 17-24-page union
#     (most served tiles') pays for 24 slots, not 32 (widths 8/16/24 cost
#     the served-program twin its code-load time with the pair bodies in,
#     j-f41a8297 vs j-b9d46049).
#     Not bitwise against the unfused call (whose 24-page groups add two
#     partial sums): f32 rounding apart.
FUSED_OPT_SLOT = "dcp_fused_decode_opt"
_FUSED_OPT_ITEMS = ("rows", "pair", "mt", "rls", "one", "pv1", "g32")
_G32_PAGES = 32
_G32_WIDTHS = (16, 24)


def fused_opt(spec: str | None = None) -> frozenset:
    """`FUSED_OPT_SLOT` (or `spec`) as a set of items."""

    if spec is None:
        spec = model_plan.value(FUSED_OPT_SLOT)
    items = frozenset(
        x.strip() for x in spec.replace("+", ",").split(",") if x.strip()
    )
    bad = items - frozenset(_FUSED_OPT_ITEMS)
    if bad:
        raise ValueError(f"{FUSED_OPT_SLOT}={spec!r}: unknown items {sorted(bad)}")
    if items:
        msa_attention_lse._proof(
            FUSED_OPT_SLOT, f"MSA fused DCP-2 decode options {sorted(items)}"
        )
    return items
# The fused call's barrier semaphore (the DCP pair's exchange kernels and the
# TP all-reduce use 0 too: every use waits for data its partner sends after
# its own barrier, so the counts cannot run ahead).
_COLLECTIVE_ID = 0
# The last tiles of a step whose partials the LSE merge waits for after the
# others' (`_body` step 4). Four keep the last real request's tile among them
# while a step has at most three padding tiles (96-row steps serve 9-12
# requests); one more padding tile only leaves that tile's copy exposed.
_LATE_TILES = 4
# Candidates `_merge_parts` compares per loop step (code size vs loop overhead).
_MERGE_UNROLL = 8
_TABLE_ROW = msa_attention_lse._TABLE_ROW
# The longest table rows the per-call page lookup copies (VMEM: a row per
# tile; code: a lane gather per 128 entries): 1M tokens at DCP 2.
_IDS_MAX_PAGES_PER_SEQ = 4096
_BLOCK_Q = msa_attention.SMALL_BATCH_BLOCK_Q
# The largest step the fused call takes (VMEM and the unrolled key stores).
# Steps attend in the unfused program's groups (`msa_dcp._SMALL_BATCH_PAGES_PER_STEP`,
# `msa_dcp.DECODE_STEP_WIDTHS`; `fused_opt` "g32" excepted), so they stay bitwise.
MAX_TOKENS = 256
# Smallest scoped-VMEM limit candidate (`tight_vmem`): larger limits cost
# ~2.5 us per call on v7x.
_VMEM_LIMIT_BYTES = 32 * 1024 * 1024
# CPU interpret mode (tests); the TPU-semantic interpreter lacks ref bitcasts.
_INTERPRET: object = True


def eligible(num_tokens: int, max_tokens: int, *, dcp: int, kv_heads: int) -> bool:
    """Whether a step of `num_tokens` rows takes the fused call (one KV head
    per DCP pair, whole 8-row tiles, at most `max_tokens` rows; a step of
    wide groups only with the default group options)."""
    return (
        dcp == 2
        and kv_heads == 1
        and 0 < num_tokens <= min(max_tokens, MAX_TOKENS)
        and num_tokens % _BLOCK_Q == 0
        and (
            num_tokens < msa_dcp._DECODE_OPT_MIN_TOKENS
            or not msa_attention_lse.decode_opt()
        )
    )


def _body_levers(opt: frozenset) -> frozenset:
    """The attention body's K16 levers (`msa_attention_lse._kernel`'s
    `precision`) of `fused_opt` items "rls" / "one" / "pv1"."""
    levers = {"k16:" + x for x in ("rls", "one", "pv1") if x in opt}
    return frozenset(levers | {"k16"}) if levers else frozenset()


def _groups(opt: frozenset) -> tuple[int, tuple[int, ...]]:
    """Pages per group and the narrower step widths of `fused_opt` items."""
    if "g32" in opt:
        return _G32_PAGES, _G32_WIDTHS
    return msa_dcp._SMALL_BATCH_PAGES_PER_STEP, msa_dcp.DECODE_STEP_WIDTHS


def _layout(
    num_tokens: int, topk: int, pages: int = msa_dcp._SMALL_BATCH_PAGES_PER_STEP
):
    """Tiles, groups per tile, work-list offsets and length of a step of
    `pages`-page groups."""
    tiles = num_tokens // _BLOCK_Q
    groups_per_tile = msa_attention._groups_per_tile(_BLOCK_Q, topk, pages)
    offsets, length = msa_attention_lse._work_offsets(
        tiles, _BLOCK_Q, topk, pages, tiles
    )
    return tiles, groups_per_tile, offsets, length


def _ids_layout(num_tokens: int, topk: int, pages: int):
    """Where the page ids of the union slots and their usable flag follow a
    step's work list (`msa_attention_lse._work_list_kernel`'s `page_ids`),
    and the length with them."""
    tiles, groups_per_tile, _, length = _layout(num_tokens, topk, pages)
    slots = tiles * groups_per_tile * pages
    ok_at = length + msa_attention_lse._round_up(slots, 128)
    return length, ok_at, ok_at + 128


def _work_length(num_tokens: int, topk: int, opt: frozenset) -> int:
    """The work list's length: with "rows", room for the page ids."""
    pages = _groups(opt)[0]
    if "rows" in opt:
        return _ids_layout(num_tokens, topk, pages)[2]
    return _layout(num_tokens, topk, pages)[3]


def _remote(src, dst, send_sem, recv_sem, axis, device, interpret):
    return pltpu.make_async_remote_copy(
        src,
        dst,
        send_sem,
        recv_sem,
        device_id=_device(axis, device, interpret),
        device_id_type=pl.DeviceIdType.MESH,
    )


def _wait(ref, sem):
    """Wait for a copy of `ref`'s size on `sem` (a local descriptor: one form
    for TPU and the CPU interpreter, whose discharge of a remote one's wait
    does not trace)."""
    pltpu.make_async_copy(ref, ref, sem).wait()


def _merge_parts(c_ref, topk, merge_ref):
    """`msa_dcp.merge_packed_candidates` of the packed lists ``c_ref [parts,
    T, 2 * topk]`` in VMEM: lists on sublanes, tokens on lanes, every place
    ranked at once (`msa_dcp._merge_kernel_rank_t`), the candidates read back
    a row at a time from `merge_ref` ``[2, parts * topk, >= T]``. The same
    packed ``[T, 2 * topk]`` (a real candidate's place is the number of real
    ones ahead of it: a higher score, or the same score and a lower block)."""
    lists = [c_ref[p].T for p in range(c_ref.shape[0])]  # [2 * topk, T] each
    s = jnp.concatenate([c[:topk] for c in lists], axis=0)
    b = jnp.concatenate([c[topk:] for c in lists], axis=0)
    num_tokens = s.shape[1]
    merge_ref[0, :, :num_tokens] = s
    merge_ref[1, :, :num_tokens] = b
    real = s > msa_dcp._NEG_INF

    def count(j, place):
        s_j = merge_ref[0, pl.ds(j, 1), :num_tokens]
        b_j = merge_ref[1, pl.ds(j, 1), :num_tokens]
        ahead = (s_j > msa_dcp._NEG_INF) & ((s_j > s) | ((s_j == s) & (b_j < b)))
        return place + ahead.astype(jnp.int32)

    place = jax.lax.fori_loop(
        0, s.shape[0], count, jnp.zeros(s.shape, jnp.int32), unroll=_MERGE_UNROLL
    )
    place = jnp.where(real, place, topk)
    picks = [
        jnp.max(jnp.where(place == k, x, empty), axis=0, keepdims=True)
        for x, empty in ((s, msa_dcp._NEG_INF), (b, -1.0))
        for k in range(topk)
    ]
    return jnp.concatenate(picks, axis=0).T


def _device(axis, device, interpret):
    # The CPU interpreter's discharge of a remote DMA takes a bare index on a
    # 1-D mesh (its dict form gathers a tuple); TPU takes the named axis.
    return device if interpret else {axis: device}


def _kernel(
    *refs, fp4: bool, selection: str = "candidates", rows: bool = False, **kwargs
):
    """`_body` with the 4-bit-only refs (scale pages, hadamard, scale page
    buffers) absent for 8/16-bit caches, the selection and work-list outputs
    present only for selection "return" and the work-list input (after the
    selection) only for "given". `rows`: the page table is the input after
    `base_ref` (HBM), not a scalar prefetch, and the last three scratch refs
    are the table-row ring (rows, semaphores, windows)."""
    given = selection == "given"
    if kwargs.pop("parts_build", False):  # the last scratch: `_merge_parts`'
        kwargs["merge_ref"], refs = refs[-1], refs[:-1]
    if kwargs.get("ids_build"):  # the last scratch: table windows, tile keys
        kwargs["windows_ref"], kwargs["tile_base_refs"] = refs[-3], refs[-2:]
        refs = refs[:-3]
    if rows:
        kwargs["table_rows"] = refs[-3:]
        refs = refs[:-3]
        rank_ref, head_ref, offset_ref, scale_row_ref = refs[:4]
        ins = refs[4:]
        at = 5 + given  # after q, the selection (and work list), the token rows
        refs = (
            rank_ref,
            ins[at],
            head_ref,
            offset_ref,
            scale_row_ref,
            *ins[:at],
            *ins[at + 1 :],
        )
    n_in = (8 if fp4 else 6) + given
    n_out = 3 if selection == "return" else 1
    prefetch, inputs = refs[:5], refs[5 : 5 + n_in]
    outs, scratch = refs[5 + n_in : 5 + n_in + n_out], refs[5 + n_in + n_out :]
    work_in = None
    if given:
        work_in = inputs[2]
        inputs = (*inputs[:2], *inputs[3:])
    if not fp4:
        inputs = (*inputs, None, None)
        scratch = (*scratch[:16], None, None, *scratch[16:])
    sel_out, work_out = outs[1:] if n_out == 3 else (None, None)
    return _body(*prefetch, *inputs, outs[0], *scratch, sel_out_ref=sel_out,
                 work_out_ref=work_out, work_in_ref=work_in, selection=selection,
                 **kwargs)


def _body(
    # scalar prefetch
    rank_ref,  # [1] this rank
    page_table_ref,  # page key -> physical page
    head_ref,  # [2] zeros: cache-row KV head 0, query-head block 0
    tile_offset_ref,  # [1] zero (read by no index map here)
    scale_row_ref,  # [1] 4-bit: this layer's first K/V scale row (`SharedScales`)
    # in
    q_ref,  # [Hl, T, D] this rank's query heads (rotated for a 4-bit cache)
    cand_ref,  # [T, 2 * topk] f32 this rank's packed candidates, or [parts, T,
    # 2 * topk] packed lists over disjoint blocks (`msa_dcp.split_merge`'s)
    local_page_ref,  # [T, 1] page key of each token's own block on this rank, -1 none
    local_limit_ref,  # [T, 1] visible slots of that page
    base_ref,  # [T, 1] seq_id * pages_per_seq, -1 for padding tokens
    kv_hbm_ref,  # the KV cache, HBM
    scale_hbm_ref,  # 4-bit: its scale pages, HBM (else None)
    hadamard_ref,  # 4-bit: [D, D] bf16 (else None)
    # out
    o_ref,  # [T, Hl * D]
    # scratch
    q_all,  # [2 Hl, T, D]
    cand_all,  # [2, T, 2 * topk] f32
    sel_ref,  # [T, topk] i32 merged selection
    keys_ref,  # [T, topk] i32 this rank's page keys
    rows_ref,  # [tiles, Bq * topk] i32 the keys per tile
    work_v,  # [1, L] i32
    work_s,  # SMEM [1, L] i32
    part_o,  # [2 Hl, T, D] f32 partial of every group head (unrounded)
    part_lse,  # [1, tiles, 1, 2 Hl * Bq] f32
    recv_o,  # [Hl, T, D] f32 the partner's partial of this rank's heads
    recv_lse,  # [1, tiles, 1, 2 Hl * Bq] f32 the partner's lse (all heads)
    m_ref,
    l_ref,
    acc_ref,
    buf_ref,
    sem_ref,
    scale_buf_ref,
    scale_sem_ref,
    send_sem,  # DMA [6]: q, candidates, partials, lse (the last tiles': 4, 5)
    recv_sem,  # DMA [6]
    local_sem,  # DMA [3]: the work list to SMEM, the table windows, work list out
    *,
    axis: str,
    sm_scale: float,
    topk: int,
    interpret: bool,
    selection: str = "candidates",
    sel_out_ref=None,  # [T, topk] i32, selection "return"
    work_out_ref=None,  # HBM [1, L] i32 the work list, selection "return"
    work_in_ref=None,  # HBM [1, L] i32 the "return" call's work list, "given"
    table_rows=None,
    ids_build: bool = False,
    ids_layout=None,  # (ids_at, ok_at): the work list's page ids (`table_rows`)
    windows_ref=None,  # [tiles_p, pages_per_seq] i32 each tile's table row
    tile_base_refs=None,  # VMEM, SMEM [1, 128] i32 each tile's first row's base
    merge_ref=None,  # VMEM [2, parts * topk, >= T] f32 (`_merge_parts`)
    pair: bool = False,
    merge_t: bool = False,
    levers: frozenset = frozenset(),
    pages_per_step: int = msa_dcp._SMALL_BATCH_PAGES_PER_STEP,
    step_widths: tuple[int, ...] = msa_dcp.DECODE_STEP_WIDTHS,
):
    """``selection`` (MSA index reuse, `msa_dcp.SELECTIONS`): "candidates"
    as served; "return" also writes the merged selection to `sel_out_ref`
    (a Full layer); "given": `cand_ref` is the merged selection ``[T, topk]``
    int32, the same on both ranks, attended as it is, with the work list the
    "return" call built from it (a Shared layer: no candidate exchange, no
    merge, no work list)."""
    given = selection == "given"
    num_heads, num_tokens, head_dim = q_ref.shape
    tiles, groups_per_tile, offsets, _ = _layout(num_tokens, topk, pages_per_step)
    max_groups = tiles * groups_per_tile
    union_len = max_groups * pages_per_step
    me = rank_ref[0]
    other = 1 - me
    if ids_build:
        # Each tile's first row's key base (`base_ref`), on lanes, to SMEM for
        # the copies of the tiles' table rows below.
        tiles_p = windows_ref.shape[0]
        tile_base = base_ref[pl.ds(0, tiles, stride=_BLOCK_Q), :]  # [tiles, 1]
        if tiles_p > tiles:
            tile_base = jnp.concatenate(
                [tile_base, jnp.full((tiles_p - tiles, 1), -1, jnp.int32)]
            )
        shape = (tiles_p, 128)
        diagonal = jax.lax.broadcasted_iota(jnp.int32, shape, 0) == (
            jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        )
        bases_v, bases_s = tile_base_refs
        bases_v[...] = jnp.sum(
            jnp.where(diagonal, jnp.broadcast_to(tile_base, shape), 0),
            axis=0,
            keepdims=True,
        )
        to_bases = pltpu.make_async_copy(bases_v, bases_s, local_sem.at[1])
        to_bases.start()

    # The served attention body over all the step's tiles in one grid step
    # (3. below; its first page copies start earlier, in 1. or 2.). Each
    # tile's partial of the partner's heads, and its lse row, go to the
    # partner as soon as the tile is done, under the later tiles' attention.
    # The partials of the tiles from `split` on (the last real request's is
    # among them while a step has at most _LATE_TILES - 1 padding tiles)
    # signal their own semaphores: the earlier tiles' rows merge (step 4)
    # while those copies are in flight.
    split = max(tiles - _LATE_TILES, 0) // 2 * 2  # 16-row (bf16 tile) aligned

    def send_tile(tile):
        rows = pl.ds(pl.multiple_of(tile * _BLOCK_Q, _BLOCK_Q), _BLOCK_Q)
        late = tile >= split
        o_sem, lse_sem = jnp.where(late, 4, 2), jnp.where(late, 5, 3)
        _remote(
            part_o.at[theirs, rows],
            recv_o.at[:, rows],
            send_sem.at[o_sem],
            recv_sem.at[o_sem],
            axis,
            other,
            interpret,
        ).start()
        _remote(
            part_lse.at[:, pl.ds(tile, 1)],
            recv_lse.at[:, pl.ds(tile, 1)],
            send_sem.at[lse_sem],
            recv_sem.at[lse_sem],
            axis,
            other,
            interpret,
        ).start()

    work = work_s.at[0]
    fp4 = scale_hbm_ref is not None
    fp4_in = (scale_hbm_ref,) if fp4 else ()
    fp4_scratch = (scale_buf_ref, scale_sem_ref) if fp4 else ()
    fp4_rows = {}
    if fp4:  # a run-time row: the layers sharing a scale page run one kernel
        scale_row = scale_row_ref[0]
        fp4_rows = {"fp4_rows": (scale_row, scale_row + 1)}

    def attend(first_copies=""):
        """The attention body; `first_copies` "start" only starts the
        first groups' page copies (`msa_attention_lse._kernel`)."""
        if pair and first_copies == "start":  # `_pair_loop` starts its own
            return
        msa_attention_lse._kernel(
            work.at[pl.ds(offsets[0], union_len)],
            work.at[pl.ds(offsets[1], max_groups)],
            work.at[pl.ds(offsets[2], max_groups)],
            page_table_ref,
            head_ref,
            tile_offset_ref,
            q_all,
            keys_ref,
            local_page_ref,
            local_limit_ref,
            kv_hbm_ref,
            *fp4_in,
            part_o,
            part_lse,
            m_ref,
            l_ref,
            acc_ref,
            buf_ref,
            sem_ref,
            *fp4_scratch,
            sm_scale=sm_scale,
            **fp4_rows,
            block_start_ref=work.at[pl.ds(offsets[3], 2)],
            tiles_per_step=tiles,
            groups_per_tile=groups_per_tile,
            transposed=False,
            step_widths=step_widths,
            carry_full_width=True,
            pages_per_step=pages_per_step,
            # The unfused decode call's body (`msa_attention_lse._chunked_call`).
            precision=(
                msa_attention_lse.max_free_levers()
                | levers
                | msa_attention_lse.decode_precision()
            ),
            table_rows=table_rows,
            pair=pair,
            tile_done=None if pair else send_tile,
            page_ids=(
                None
                if ids_layout is None
                else (
                    work.at[pl.ds(ids_layout[0], union_len)],
                    work[ids_layout[1]] == 1,
                )
            ),
            first_copies="" if pair else first_copies,
        )

    # This rank's packed candidates, merged here from its parts' lists.
    cand_own = cand_ref
    if not given and len(cand_ref.shape) == 3:
        cand_all[me] = _merge_parts(cand_ref, topk, merge_ref)
        cand_own = cand_all.at[me]

    # Given: the "return" call's work list (HBM) to SMEM, under the barrier.
    to_smem = pltpu.make_async_copy(
        work_in_ref if given else work_v, work_s, local_sem.at[0]
    )
    if given:
        to_smem.start()

    # 1. Both ranks are in the call (their scratch is live); exchange the
    # query heads and the candidates.
    if not interpret:  # the CPU interpreter runs the ranks in lockstep
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id={axis: other},
            device_id_type=pl.DeviceIdType.MESH,
        )
        pl.semaphore_wait(barrier, 1)
    mine_heads = pl.ds(pl.multiple_of(me * num_heads, num_heads), num_heads)
    theirs = pl.ds(pl.multiple_of(other * num_heads, num_heads), num_heads)
    if not given:  # first: the merge waits for them, the attention for the queries
        _remote(
            cand_own,
            cand_all.at[me],
            send_sem.at[1],
            recv_sem.at[1],
            axis,
            other,
            interpret,
        ).start()
    _remote(
        q_ref,
        q_all.at[mine_heads],
        send_sem.at[0],
        recv_sem.at[0],
        axis,
        other,
        interpret,
    ).start()
    q_all[mine_heads] = q_ref[...]
    if given:  # the first groups' pages copy under the query exchange
        to_smem.wait()
        attend("start")
    if not given and cand_own is cand_ref:
        cand_all[me] = cand_ref[...]
    if ids_build:
        # Each tile's row of the page table (its first row's request), for
        # the page ids of its union (`_work_list_kernel`'s `page_ids`).
        to_bases.wait()
        width = windows_ref.shape[1]
        for t in range(tiles):
            start = bases_s[0, t]

            @pl.when(start >= 0)
            def _window(t=t, start=start):
                pltpu.make_async_copy(
                    # a request's row: a multiple of pages_per_seq (`ids_on`)
                    page_table_ref.at[
                        pl.ds(pl.multiple_of(start, _TABLE_ROW), width)
                    ],
                    windows_ref.at[t],
                    local_sem.at[1],
                ).start()
    if not given:
        _wait(cand_all.at[other], recv_sem.at[1])

    # 2. The global selection, this rank's page keys of it (as
    # `msa_dcp._attend_selected`), and the work list.
    if given:
        sel_ref[...] = cand_ref[...]
    else:
        merge = msa_dcp._merge_kernel_rank_t if merge_t else msa_dcp._merge_kernel
        merge(cand_all, sel_ref, topk=topk)
    sel = sel_ref[...]
    if sel_out_ref is not None:
        sel_out_ref[...] = sel
    base = base_ref[...]
    mine = (sel >= 0) & ((sel & 1) == me) & (base >= 0)
    keys = jnp.where(mine, base + (sel >> 1), -1)
    keys_ref[...] = keys
    if not given:
        # Each tile's keys on one row (slot-major): its slots' rows by
        # sublane-strided loads, side by side.
        rows_ref[...] = jnp.concatenate(
            [
                keys_ref[pl.ds(slot, tiles, stride=_BLOCK_Q), :]
                for slot in range(_BLOCK_Q)
            ],
            axis=1,
        )
        page_ids = None
        if ids_build:
            for t in range(tiles):
                pl.when(bases_s[0, t] >= 0)(
                    functools.partial(_wait, windows_ref.at[t], local_sem.at[1])
                )
            page_ids = (windows_ref, tile_base, *ids_layout)
        msa_attention_lse._work_list_kernel(
            rows_ref,
            work_v,
            block_q=_BLOCK_Q,
            pages_per_step=pages_per_step,
            tiles_per_step=tiles,
            offsets=offsets,
            page_ids=page_ids,
        )
    if not given:
        to_smem.start()
    if work_out_ref is not None:  # for the Shared layer's call (HBM)
        work_out = pltpu.make_async_copy(work_v, work_out_ref, local_sem.at[2])
        work_out.start()
    if not given:
        to_smem.wait()
        attend("start")
    # The partner's query heads are first read here: their copy overlaps
    # the merge and the work list (given: the keys), and the first pages'.
    _wait(q_all.at[theirs], recv_sem.at[0])

    # 3. The attention body.
    attend("started")

    # 4. The partner's partials of this rank's heads and its LSEs (`pair`:
    # all sent here), and the LSE merge (`msa_dcp._merge_partials_kernel`),
    # ranks in order: the tiles before `split` while the last ones' partials
    # are in flight. The lse rows are lane-dense per tile (lane h * Bq + t
    # over the group's heads); this rank's heads are lanes [me * Hl * Bq,
    # (me + 1) * Hl * Bq).
    lanes = num_heads * _BLOCK_Q
    first = me == 0
    own_part = part_o.at[mine_heads]

    def merge_rows(t0, t1):
        """Output rows of tiles [t0, t1)."""
        n = t1 - t0
        own_lse = part_lse[0, t0:t1, 0, :]  # [n, 2 Hl Bq]
        peer_lse = recv_lse[0, t0:t1, 0, :]
        lse0 = jnp.where(first, own_lse, peer_lse)
        lse1 = jnp.where(first, peer_lse, own_lse)
        peak = jnp.maximum(lse0, lse1)
        peak = jnp.where(jnp.isinf(peak), 0.0, peak)
        total = peak + jnp.log(jnp.exp(lse0 - peak) + jnp.exp(lse1 - peak))
        weights = []
        for lse in (lse0, lse1):
            w = jnp.exp(lse - total)
            w = jnp.where(w > 0, w, 0.0)
            w = jnp.where(first, w[:, :lanes], w[:, lanes:])  # [n, Hl Bq]
            rows = max(8, -(-n // 8) * 8)
            if rows > n:
                w = jnp.concatenate([w, jnp.zeros((rows - n, lanes), w.dtype)], axis=0)
            weights.append(w.T)  # [Hl Bq, rows]: row h * Bq + t, column tile
        r0, r1 = t0 * _BLOCK_Q, t1 * _BLOCK_Q
        for h in range(num_heads):
            cols = []
            for w_t in weights:
                head = w_t[h * _BLOCK_Q : (h + 1) * _BLOCK_Q]
                col = jnp.concatenate([head[:, j : j + 1] for j in range(n)], axis=0)
                cols.append(jnp.broadcast_to(col, (r1 - r0, head_dim)))
            own = own_part[h, r0:r1].astype(o_ref.dtype).astype(jnp.float32)
            peer = recv_o[h, r0:r1].astype(o_ref.dtype).astype(jnp.float32)
            p0 = jnp.where(first, own, peer)
            p1 = jnp.where(first, peer, own)
            merged = (p0 * cols[0] + p1 * cols[1]).astype(o_ref.dtype)
            if hadamard_ref is not None:  # back from the rotated basis
                merged = jnp.dot(
                    merged, hadamard_ref[...], preferred_element_type=jnp.float32
                )
                merged = (merged * (1.0 / head_dim)).astype(o_ref.dtype)
            o_ref[r0:r1, h * head_dim : (h + 1) * head_dim] = merged

    if pair:
        _remote(
            part_o.at[theirs],
            recv_o,
            send_sem.at[2],
            recv_sem.at[2],
            axis,
            other,
            interpret,
        ).start()
        _remote(
            part_lse, recv_lse, send_sem.at[3], recv_sem.at[3], axis, other, interpret
        ).start()
        _wait(recv_o, recv_sem.at[2])
        _wait(recv_lse, recv_sem.at[3])
        merge_rows(0, tiles)
    else:
        if split:
            _wait(recv_o.at[:, : split * _BLOCK_Q], recv_sem.at[2])
            _wait(recv_lse.at[:, :split], recv_sem.at[3])
            merge_rows(0, split)
        _wait(recv_o.at[:, split * _BLOCK_Q :], recv_sem.at[4])
        _wait(recv_lse.at[:, split:], recv_sem.at[5])
        merge_rows(split, tiles)
    if work_out_ref is not None:
        work_out.wait()
    _wait(q_ref, send_sem.at[0])
    if not given:
        _wait(cand_own, send_sem.at[1])
    if pair:
        _wait(recv_o, send_sem.at[2])
        _wait(part_lse, send_sem.at[3])
    else:
        if split:
            _wait(recv_o.at[:, : split * _BLOCK_Q], send_sem.at[2])
            _wait(part_lse.at[:, :split], send_sem.at[3])
        _wait(recv_o.at[:, split * _BLOCK_Q :], send_sem.at[4])
        _wait(part_lse.at[:, split:], send_sem.at[5])


def fused_attend_and_merge(
    rank: jax.Array,
    q: jax.Array,
    kv_cache: jax.Array,
    candidates: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    scale_cache: jax.Array | None = None,
    hadamard: jax.Array | None = None,
    *,
    axis: str,
    dcp: int,
    sm_scale: float,
    topk: int,
    interpret: bool = False,
    selection: str = "candidates",
    work: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """`msa_dcp.attend_and_merge` (DCP 2, one KV head; any of
    `msa_dcp.SELECTIONS`: "return" also returns the merged selection
    ``[T, 1, topk]`` int32 and this rank's work list over it ``[1,
    work_list_length(T, topk)]`` int32; "given" takes them as `candidates`
    and `work`) in one Pallas call: the same arguments inside a ``shard_map`` over
    `axis`, this rank's head-major ``q [Hl, T, D]`` (rotated, with the
    `scale_cache` and `hadamard` of a 4-bit cache) and packed ``candidates
    [T, 2 * topk]`` (or ``[parts, T, 2 * topk]``: packed lists over disjoint
    blocks, merged in the call as `msa_dcp.split_merge` merges them) -> its
    heads' merged (unrotated) output ``[T, Hl * D]``,
    bitwise equal to the unfused program's (`fused_opt` "g32": f32 rounding
    apart)."""
    if dcp != 2:
        raise ValueError(f"the fused DCP attention pairs two ranks, got dcp={dcp}")
    if selection not in msa_dcp.SELECTIONS:
        raise ValueError(f"selection must be one of {msa_dcp.SELECTIONS}, got {selection!r}")
    if (work is not None) != (selection == "given"):
        raise ValueError("a work list comes with (and only with) selection 'given'")
    num_heads, num_tokens, head_dim = q.shape
    if num_tokens % _BLOCK_Q or num_tokens > MAX_TOKENS:
        raise ValueError(
            f"{num_tokens} rows: need a multiple of {_BLOCK_Q} up to {MAX_TOKENS}"
        )
    scale_cache, scale_row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    msa_attention_lse._check_rows(kv_cache, head_dim, 0)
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
    opt = fused_opt()
    pages_per_step, step_widths = _groups(opt)
    tiles = num_tokens // _BLOCK_Q
    length = _work_length(num_tokens, topk, opt)
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    group_heads = 2 * num_heads
    rows = group_heads * _BLOCK_Q
    ring = 1 + (msa_attention_lse._FP4_PREFETCH if scale_cache is not None else 1)
    pair = "pair" in opt
    if pair:  # `_pair_loop`: two running groups + two in flight
        ring = 4
    table = page_table_lib.prefetch(block_tables, kv_cache.shape[0])
    rows_short = table.shape[0] % msa_attention_lse._TABLE_ROW
    stream_rows = "rows" in opt and not (rows_short and page_table_lib.is_packed(table))
    if stream_rows and rows_short:
        table = jnp.pad(table, (0, msa_attention_lse._TABLE_ROW - rows_short))
    given = selection == "given"
    # Page ids looked up once per call from each tile's table row (int32
    # tables: a packed table's rows are split between its halves): the
    # attention body then reads no table rows. Valid while every tile's
    # keys are its first row's request's (decode rows of 8 per request).
    ids_on = (
        stream_rows
        and not pair
        and not page_table_lib.is_packed(table)
        and pages_per_seq % msa_attention_lse._TABLE_ROW == 0
        and pages_per_seq <= _IDS_MAX_PAGES_PER_SEQ
    )
    ids_build = ids_on and not given
    rows_scratch = (
        [
            pltpu.SMEM(
                (ring * pages_per_step * msa_attention_lse._TABLE_ROW,), table.dtype
            ),
            pltpu.SemaphoreType.DMA((ring,)),
            pltpu.SMEM((2 * ring,), jnp.int32),
        ]
        if stream_rows
        else []
    )
    fp4 = scale_cache is not None
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    fp4_scratch = (
        [
            pltpu.VMEM((ring, pages_per_step, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.SemaphoreType.DMA((ring, 1)),
        ]
        if fp4
        else []
    )
    parts_build = candidates.ndim == 3 and not given
    parts_scratch = (
        [
            pltpu.VMEM(
                (
                    2,
                    candidates.shape[0] * topk,
                    msa_attention_lse._round_up(num_tokens, 128),
                ),
                jnp.float32,
            )
        ]
        if parts_build
        else []
    )
    windows_scratch = (
        [
            pltpu.VMEM((-(-tiles // 8) * 8, pages_per_seq), jnp.int32),
            pltpu.VMEM((1, 128), jnp.int32),
            pltpu.SMEM((1, 128), jnp.int32),
        ]
        if ids_build
        else []
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4 if stream_rows else 5,
        grid=(1,),
        in_specs=[vmem] * 2
        + ([hbm] if given else [])
        + [vmem] * 3
        + ([hbm] if stream_rows else [])
        + ([hbm, hbm, vmem] if fp4 else [hbm]),
        out_specs=(vmem, vmem, hbm) if selection == "return" else vmem,
        scratch_shapes=[
            pltpu.VMEM((group_heads, num_tokens, head_dim), q.dtype),
            pltpu.VMEM((2, num_tokens, 2 * topk), jnp.float32),
            pltpu.VMEM((num_tokens, topk), jnp.int32),
            pltpu.VMEM((num_tokens, topk), jnp.int32),
            pltpu.VMEM((tiles, _BLOCK_Q * topk), jnp.int32),
            pltpu.VMEM((1, length), jnp.int32),
            pltpu.SMEM((1, length), jnp.int32),
            # The partials in f32 (8-row tiles store at 8-row offsets; a
            # bf16 buffer's 16-row tiles do not lower), rounded to q's dtype
            # where the unfused path stores them.
            pltpu.VMEM((group_heads, num_tokens, head_dim), jnp.float32),
            pltpu.VMEM((1, tiles, 1, rows), jnp.float32),
            pltpu.VMEM((num_heads, num_tokens, head_dim), jnp.float32),
            pltpu.VMEM((1, tiles, 1, rows), jnp.float32),
            # m, l, acc and the page ring of `msa_attention_lse._attention_call`
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, head_dim), jnp.float32),
            pltpu.VMEM(
                (ring, pages_per_step, 1, rows_per_page, packing, row_width),
                kv_cache.dtype,
            ),
            pltpu.SemaphoreType.DMA((ring, 1)),
            *fp4_scratch,
            pltpu.SemaphoreType.DMA((6,)),
            pltpu.SemaphoreType.DMA((6,)),
            pltpu.SemaphoreType.DMA((3,)),
            *rows_scratch,
            *windows_scratch,
            *parts_scratch,
        ],
    )
    out_shape = jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), q.dtype)
    if selection == "return":
        out_shape = (
            out_shape,
            jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32),
            jax.ShapeDtypeStruct((1, length), jnp.int32),
        )
    if given:
        cand_in = candidates.reshape(num_tokens, topk).astype(jnp.int32)
    else:
        cand_in = candidates.astype(jnp.float32)
    res = tight_vmem.pallas_call(
        functools.partial(
            _kernel,
            fp4=fp4,
            selection=selection,
            rows=stream_rows,
            pair=pair,
            merge_t="mt" in opt,
            levers=_body_levers(opt),
            pages_per_step=pages_per_step,
            step_widths=step_widths,
            ids_build=ids_build,
            parts_build=parts_build,
            ids_layout=(
                _ids_layout(num_tokens, topk, pages_per_step)[:2] if ids_on else None
            ),
            axis=axis,
            sm_scale=sm_scale,
            topk=topk,
            interpret=interpret,
        ),
        grid_spec=grid_spec,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=_INTERPRET if interpret else False,
        name="minimax_m3_msa_dcp_fused_decode",
    )(
        rank,
        *(() if stream_rows else (table,)),
        jnp.zeros((2,), jnp.int32),
        jnp.zeros((1,), jnp.int32),
        jnp.full((1,), scale_row0, jnp.int32),
        q,
        cand_in,
        *((work,) if given else ()),
        local_page[:, None],
        local_limit[:, None],
        base[:, None],
        *((table,) if stream_rows else ()),
        kv_cache,
        *((scale_cache, hadamard.astype(q.dtype)) if fp4 else ()),
    )
    if selection == "return":
        out, sel, work_list = res
        return out, sel[:, None, :], work_list
    return res


def work_list_length(num_tokens: int, topk: int) -> int:
    """The length of the work list a "return" call returns (`fused_opt` as
    a program traced now reads it)."""
    return _work_length(num_tokens, topk, fused_opt())
