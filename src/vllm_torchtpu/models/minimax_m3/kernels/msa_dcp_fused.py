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
   of the wait for the partner's query heads;
4. a remote DMA of the partner's heads' partial and LSE into its VMEM, and
   the LSE merge (plus, 4-bit, the inverse rotation) of this rank's heads
   (`msa_dcp._merge_partials_kernel`'s arithmetic, in the same order): the
   earlier tiles' rows first, while the last tiles' partials are in flight
   (they signal their own semaphores).

Every arithmetic step is the unfused path's, so the output is bitwise equal
(selection and work list are integer; the attention body is shared; the
merge repeats `merge_partials`' f32 ops element by element).
"""

import contextlib
import dataclasses
import functools
import itertools
import threading

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# A parent kernel (kernels/experimental/mkb) that runs this body next to other stages with their own barrier rounds
# sets BARRIER_OVERRIDE[0] to a dedicated REGULAR semaphore (same scratch address on every rank) while it traces this
# stage: barrier counts are fungible, so stages sharing the call's one barrier semaphore could consume each other's
# signals. None = the call's barrier semaphore (the standalone served call).
BARRIER_OVERRIDE = [None]
# A parent whose entry barrier round already covers the DCP partner, with this
# stage's scratch living for the whole call, sets BARRIER_SKIP[0] = True: no
# round of this stage's own (TPU_MINIMAX_M3_MK_C32_ENTRY_BARRIER).
BARRIER_SKIP = [False]


def _barrier_semaphore():
    return BARRIER_OVERRIDE[0] if BARRIER_OVERRIDE[0] is not None else pltpu.get_barrier_semaphore()


from vllm_torchtpu.kernels import stacked as stacked_ops
from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

FUSED_ENV = "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS"
# TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT ("+" / "," separated; empty = off, the
# default), read when a program is traced:
#   rows: the page table stays out of SMEM (no scalar prefetch of the whole
#     table, ~8.5 us a call at 512 KiB); each page group copies its table
#     rows into an SMEM ring a group ahead (`msa_attention_lse._kernel`'s
#     `table_rows`, as the streamed unfused calls do).
#   pair: one-group tiles run two at a time (`msa_attention_lse._pair_loop`,
#     a ring of 4 group slots); with "rows" its table rows stream too.
#   es: early send. The group's query heads sit partner-first in VMEM
#     (rows of the partner's heads, then this rank's) and run as two
#     independent halves (`msa_attention_lse._kernel`'s `row_split`): each
#     tile's partner half is copied to the partner as soon as it is stored,
#     under this rank's half of the attention (and the later tiles), instead
#     of after the whole attention. Per-row arithmetic unchanged: bitwise.
#   pk: fewer operands for the call's prologue to copy in: the three [T, 1]
#     per-token words (own page, its limit, table base) as one [T, 3] input
#     (split into scratch in the kernel), the rank and the two zero scalar
#     prefetches as one, and the 4-bit inverse rotation's Sylvester matrix
#     built in the kernel (entries (-1)^popcount(i & j), exact in bf16)
#     instead of read from a [D, D] input. Same values: bitwise.
#   sh: the attention reads the cache's one KV head as a static 0 (page
#     copies of the whole row width at a static offset). Same pages: bitwise.
#   wu: the work list's per-tile unions reduce over sublanes only
#     (`msa_attention_lse._dense_union_row_sub`: no [n, n] lane reductions on
#     the XLU). The same unions: bitwise.
#   rp (with pk and rows): each table-row ring slot's first window (from its
#     tile's table base) is copied at the call's entry, under the barrier
#     and the exchanges, instead of after the work list; a first group whose
#     pages fit it adopts it. Same table words: bitwise.
#   et: early tile send. Each tile's partial rows of the partner's heads
#     and its lse row go to the partner as soon as the tile is stored (under
#     the later tiles' attention), not after the whole attention; no head
#     split. Bitwise.
#   ai (with pk): the query heads, candidates and per-token words stay in
#     HBM (no prologue copies into VMEM before the body starts): the remote
#     copies read them there, and their local copies run beside the
#     exchange. Same values: bitwise.
#   cs (with pk; read when the 4-bit DCP op is built, ops/msa.py): the fused
#     steps' score op returns the block scores and this call picks the local
#     candidates itself (`fused_attend_and_merge` from_scores), between the
#     barrier signal and wait: the separate candidates call is gone. Bitwise.
#   mt: the candidate merge runs transposed (`msa_dcp._merge_kernel_t`: slots on
#     sublanes, tokens on lanes; each pick reduces on the VPU instead of
#     across lanes on the XLU): the same picks in the same order (c16 int4
#     bench: -2.5..-4 us a call at T8..256, rows and pair+rows).
#   qx: exchange order. The candidates' remote copy starts before the
#     query heads' (the merge waits for the candidates, the attention for
#     the queries), and the wait for the partner's query heads sits right
#     before the attention body, so their copy runs under the merge and the
#     work list. Issue / wait order only: bitwise.
#   rk: the candidate merge ranks every real candidate at once
#     (`msa_dcp._merge_kernel_rank_t`: independent compare-sums, not topk
#     dependent max / min steps): `merge_candidates`' picks, ties and missing
#     candidates included. Replaces `mt`'s merge when both are set.
#   kr: the tiles' key rows by sublane-strided loads of each slot's rows,
#     put side by side, instead of one single-row store per token row: the
#     same [tiles, 8 * topk] rows. Bitwise.
#   rls: 4-bit pages read through their u32 words (`msa_attention_lse.k16_levers`
#     "rls": no relayout of the page rows) in the attention body.
#   one: 4-bit max-free calls run one step body per width for one-group and
#     carried groups (K16 "one"): half the bodies, and the last group of a
#     tile of several runs at its own width instead of the full one.
#   (rls + one, 4-bit max-free, served-like unions of 9-35 pages a tile, kernel
#   bench on one core: -0.3..-10% a call at T16..128.)
# The same pages into the same slots and the same per-tile softmax: bitwise.
#   pv1: the attention body's p @ v runs one dot a page, chained in the MXU
#     result buffer (K16 "pv1": 16 fewer pops and adds a page). Not bitwise
#     against the unfused call: f32 rounding apart.
#   g32: groups of `_G32_PAGES` pages, at widths `_G32_WIDTHS` below: a tile
#     whose union holds 25-32 pages runs one group, not a full 24-page group
#     and a second one, and the call's code stays below the 24-page groups'
#     (two widths, not three: AOT at T128 with rls+one+pv1, 12.9k bundles
#     against 14.3k; widths 8/16/24 below 32 pages, 19.1k, gave back the
#     rls+one gain of the served-program twin, j-f41a8297 vs j-b9d46049).
#     Not bitwise against the unfused call (whose 24-page groups add two
#     partial sums): f32 rounding apart.
#   ip (read in ops/msa.py): on index-split steps without index reuse, the
#     call takes the lanes' packed candidate lists ([parts, T, 2 * topk]) and
#     merges them itself (`_merge_parts`, ahead of the barrier) instead of
#     the XLA `msa_dcp.split_merge` between the lane exchange and the call:
#     the same candidates, so bitwise. Not with ai / cs (`takes_parts`).
#   pes (with pair; "et" on no_pair steps): early send under "pair" ("et"'s sends,
#     which pair mode drops): each tile's partial rows of the partner's heads
#     and its lse row go to the partner as soon as `_pair_loop` stores them
#     (a pair's two tiles after their one store, a tile run alone after its
#     own write), under the later tiles' attention, not after the whole
#     attention; the same copies and semaphores as "et" (the last tiles' on
#     4, 5). No head split ("es"' `row_split` does not run with pair). The
#     same values: bitwise against pair without it.
FUSED_OPT_ENV = "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"
_FUSED_OPT_ITEMS = (
    "rows", "pair", "mt", "es", "pk", "sh", "wu", "rp", "et", "ai", "cs", "qx", "rk",
    "kr", "rls", "one", "g32", "pv1", "ip", "pes",
)


# Items that do not run with "pair" (its own group loop: "es"' head split does
# not run there and "et"'s sends take "pes" instead; its first table-row copies
# do not adopt "rp"'s entry windows, which then stay unwaited: a semaphore
# left nonzero at exit, j-2f9c4c80) and "cs" (scores in; tested without pair,
# and one 128-row block at most).
_NOT_WITH_PAIR = ("es", "et", "rp", "cs")
CS_MAX_TOKENS = 128
_G32_PAGES = 32
_G32_WIDTHS = (16,)


def effective_opt(num_tokens: int, spec: str | None = None) -> frozenset:
    """`fused_opt` minus the items a step of `num_tokens` rows cannot run
    (logged once per dropped item): with "pair", `_NOT_WITH_PAIR`; "cs" past
    `CS_MAX_TOKENS` rows."""
    opt = fused_opt(spec)
    drop = set()
    if "pair" in opt and not _ALLOW_UNSAFE_PAIR:
        drop |= opt & set(_NOT_WITH_PAIR)
    if "cs" in opt and num_tokens > CS_MAX_TOKENS:
        drop.add("cs")
    for item in sorted(drop):
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).warning_once(
            "%s: item %r is off for this step (pair mode or %d rows > %d for cs)",
            FUSED_OPT_ENV, item, num_tokens, CS_MAX_TOKENS,
        )
    return opt - drop


def takes_parts(num_tokens: int, spec: str | None = None) -> bool:
    """fused_opt "ip": a non-reuse index-split step of `num_tokens` rows hands
    the fused call its lanes' candidate lists unmerged (`_merge_parts` in the
    call). Off with "ai" / "cs", whose candidates do not take parts."""
    opt = effective_opt(num_tokens, spec)
    return "ip" in opt and not opt & {"ai", "cs"}


# opt_scope(spec): the options a trace on this thread takes instead of `FUSED_OPT_ENV` (an MKB program traced under
# its own options, e.g. the ws c4 attention next to the served c32 fused env; a parameter, not os.environ, so no other
# os.environ writer or thread can change what the trace reads).
_OPT_TLS = threading.local()


@contextlib.contextmanager
def opt_scope(spec: str | None):
    prev = getattr(_OPT_TLS, "spec", None)
    _OPT_TLS.spec = spec
    try:
        yield
    finally:
        _OPT_TLS.spec = prev


def fused_opt(spec: str | None = None) -> frozenset:
    """`FUSED_OPT_ENV` (or `spec`, or the thread's opt_scope) as a set of items."""
    import os

    if spec is None:
        spec = getattr(_OPT_TLS, "spec", None)
    if spec is None:
        spec = os.environ.get(FUSED_OPT_ENV, "")
    items = frozenset(
        x.strip() for x in spec.replace("+", ",").split(",") if x.strip()
    )
    bad = items - frozenset(_FUSED_OPT_ITEMS)
    if bad:
        raise ValueError(f"{FUSED_OPT_ENV}={spec!r}: unknown items {sorted(bad)}")
    if items:
        msa_attention_lse._proof(
            FUSED_OPT_ENV, f"MSA fused DCP-2 decode options {sorted(items)}"
        )
    return items
# TPU_MINIMAX_M3_DCP_FUSED_DECODE_PROBE: timing probes (removal arms of the
# decomposition bench, wrong outputs; never served). Items ("+" separated):
#   empty: the call writes zeros and returns (launch, operand copies);
#   noxin / noxout: no remote copies of the query heads and candidates /
#     of the partials (local stand-ins); nobar: no barrier (needs both);
#   nomerge: this rank's own candidates as the selection; wl2: the work list
#     twice; noattn: no attention (zero partials); nop / nopd / nos: the
#     attention's page copies with no work / neither / work with no copies;
#   nolse: no LSE merge (own partials out); nohad: no inverse rotation;
#   wlk2 / sm2: the work-list kernel / its VMEM->SMEM copy twice; rw2: one
#     extra table-row window copy waited before the attention ("rows").
PROBE_ENV = "TPU_MINIMAX_M3_DCP_FUSED_DECODE_PROBE"
_PROBE_ITEMS = (
    "empty", "noxin", "noxout", "nobar", "nomerge", "wl2", "noattn", "nop",
    "nopd", "nos", "nolse", "nohad", "wlk2", "sm2", "rw2", "sc",
)


def probe(spec: str | None = None) -> frozenset:
    """`PROBE_ENV` (or `spec`) as a set of items."""
    import os

    if spec is None:
        spec = os.environ.get(PROBE_ENV, "")
    items = frozenset(
        x.strip() for x in spec.replace("+", ",").split(",") if x.strip()
    )
    bad = items - frozenset(_PROBE_ITEMS)
    if bad:
        raise ValueError(f"{PROBE_ENV}={spec!r}: unknown items {sorted(bad)}")
    if "nobar" in items and not {"noxin", "noxout"} <= items:
        raise ValueError(f"{PROBE_ENV}: nobar needs noxin and noxout")
    return items


# The fused call's barrier semaphore (the DCP pair's exchange kernels and the
# TP all-reduce use 0 too: every use waits for data its partner sends after
# its own barrier, so the counts cannot run ahead).
_COLLECTIVE_ID = 0
# The last tiles of a step whose partials the LSE merge waits for after the
# others' (`_body` step 4). Four keep the last real request's tile among them
# while a step has at most three padding tiles (96-row steps serve 9-12
# requests); one more padding tile only leaves that tile's copy exposed.
# (Tests: a value past the step's tiles waits for all at once, as before.)
_LATE_TILES = 4
_BLOCK_Q = msa_attention.SMALL_BATCH_BLOCK_Q
# Candidates `_merge_parts` compares per loop step (code size vs loop overhead).
_MERGE_UNROLL = 8
# The largest step the fused call takes (VMEM and the unrolled key stores).
# Steps attend in the unfused program's groups (`msa_dcp._SMALL_BATCH_PAGES_PER_STEP`,
# `msa_dcp.DECODE_STEP_WIDTHS`; `fused_opt` "g32" excepted), so they stay bitwise.
MAX_TOKENS = 256
# Smallest scoped-VMEM limit candidate (`tight_vmem`): larger limits cost
# ~2.5 us per call on v7x.
_VMEM_LIMIT_BYTES = 32 * 1024 * 1024
# Tests (CPU interpret): read every DMA semaphore at exit and fail if any is
# nonzero (a started copy with no wait halts a TPU core: j-2f9c4c80).
_CHECK_SEMS = False
_SEM_LOG: list = []
# Tests: let `effective_opt` keep items pair mode drops (to reproduce faults).
_ALLOW_UNSAFE_PAIR = False
# Tests: "es" sends this rank's own half instead of the partner's (a fault
# the bitwise oracle must catch).
_MUTATE_ES = False
# Tests: "pk" splits the own page into the limit column (a fault).
_MUTATE_PK = False
# Tests: "rp" copies its window one table row past the start it records.
_MUTATE_RP = False
# Tests: "kr" gives each tile the key rows of the tile in the mirrored place.
_MUTATE_KR = False
# Tests: False starts the attention's first page copies in its body, after
# the wait for the partner's query heads (the order before `first_copies`).
_EARLY_FIRST_COPIES = True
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
    ranked at once, the candidates read back a row at a time from
    `merge_ref` ``[2, parts * topk, >= T]``. The same packed ``[T, 2 *
    topk]`` (a real candidate's place is the number of real ones ahead of
    it: a higher score, or the same score and a lower block)."""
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
    # A callable axis maps the DCP index to the device id itself (the decode
    # megakernel runs this body under the 1-D TP mesh, kernels/experimental/mkb).
    if callable(axis):
        return axis(device, interpret)
    return device if interpret else {axis: device}


def _sylvester(n: int, dtype) -> jax.Array:
    """`msa_fp4.hadamard(n)` built in the kernel: ``(-1)^popcount(i & j)``."""
    i = jax.lax.broadcasted_iota(jnp.int32, (n, n), 0)
    j = jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)
    x = i & j
    shift = 1
    while shift < n:
        shift *= 2
    shift //= 2
    while shift >= 1:  # fold the bits: bit 0 ends as the parity
        x = x ^ (x >> shift)
        shift //= 2
    return jnp.where((x & 1) == 0, 1.0, -1.0).astype(dtype)


def _kernel_packed(
    *refs, fp4: bool, rows: bool = False, rows_ahead: int = 0,
    async_inputs: bool = False, from_scores=None, **kwargs,
):
    """`_kernel` with the "pk" operands: one scalar prefetch ``[rank, 0, 0,
    0]`` (then the table unless `rows`), the per-token words as one ``[T,
    3]`` input in place of three ``[T, 1]`` ones, no hadamard input, and
    three ``[T, 1]`` scratch refs last that the words are split into.
    `rows_ahead` ("rp"): the scalar prefetch also holds, from word 4, the
    table word of each table-row ring slot's early window copy (-1 none)."""
    if kwargs.pop("stage_build", False):  # the last 3 scratch: `_body`'s `stage`
        kwargs["stage"], refs = refs[-3:], refs[:-3]
    if kwargs.pop("parts_build", False):  # the last scratch: `_merge_parts`'
        kwargs["merge_ref"], refs = refs[-1], refs[:-1]
    if from_scores is not None:  # "cs": the scores in, the local top-k here
        cand_own, *slot_scratch = refs[-8:]
        refs = refs[:-8]
    if async_inputs:  # "ai": q, candidates and words in HBM (ANY)
        tok_v, in_sems = refs[-2:]
        refs = refs[:-2]
    lp_s, ll_s, base_s = refs[-3:]
    refs = refs[:-3]
    sp = refs[0]
    n_sp = 1 if rows else 2
    table = () if rows else (refs[1],)
    q_ref, cand_ref, tok_ref = refs[n_sp : n_sp + 3]
    rest = refs[n_sp + 3 :]
    if from_scores is not None:
        pos_ref, rest = rest[0], rest[1:]
        scores_hbm = cand_ref
        cand_ref = cand_own

        def cand_fill():
            msa_dcp._slot_candidates_kernel(
                sp.at[pl.ds(0, 1)], pos_ref, scores_hbm, cand_own, *slot_scratch,
                num_rows=cand_own.shape[0], pair=1, **from_scores,
            )  # fmt: skip

        kwargs["cand_fill"] = cand_fill

    def split_words(tok_ref=tok_ref):
        tok = tok_ref[...]
        lp_s[...] = tok[:, 0:1]
        ll_s[...] = tok[:, 0:1] if _MUTATE_PK else tok[:, 1:2]
        base_s[...] = tok[:, 2:3]

    if async_inputs:
        words = pltpu.make_async_copy(tok_ref, tok_v, in_sems.at[2])
        words.start()

        def after_inputs():
            words.wait()
            split_words(tok_v)

        kwargs["async_in"] = (in_sems, after_inputs)
    else:
        split_words()
    # Inputs after the per-token words: [table (rows)], kv, [scale (4-bit)].
    n_tail = (1 if rows else 0) + (2 if fp4 else 1)
    tail_in, rest = rest[:n_tail], rest[n_tail:]
    had = ("gen",) if fp4 else ()
    std = (
        sp.at[pl.ds(0, 1)], *table, sp.at[pl.ds(1, 2)], sp.at[pl.ds(3, 1)],
        q_ref, cand_ref, lp_s, ll_s, base_s, *tail_in, *had, *rest,
    )  # fmt: skip
    if rows_ahead:
        kwargs["rows_ahead"] = sp.at[pl.ds(4, rows_ahead)]
    if rows:  # `_kernel`'s rows order: prefetch (3), then the inputs
        std = (std[0], std[1], std[2], *std[3:])
    return _kernel(*std, fp4=fp4, rows=rows, **kwargs)


def _kernel(
    *refs, fp4: bool, selection: str = "candidates", rows: bool = False, **kwargs
):
    """`_body` with the 4-bit-only refs (scale pages, hadamard, scale page
    buffers) absent for 8/16-bit caches, and the selection output present
    only for selection "return". `rows`: the page table is the input after
    `base_ref` (HBM), not a scalar prefetch, and the last three scratch refs
    are the table-row ring (rows, semaphores, windows). `parts_build`: the
    last scratch ref is `_merge_parts`' (after those); `stage_build`: the
    last three are `_body`'s `stage` (after all)."""
    if kwargs.pop("stage_build", False):
        kwargs["stage"], refs = refs[-3:], refs[:-3]
    if kwargs.pop("parts_build", False):  # the last scratch: `_merge_parts`'
        kwargs["merge_ref"], refs = refs[-1], refs[:-1]
    if rows:
        kwargs["table_rows"] = refs[-3:]
        refs = refs[:-3]
        rank_ref, head_ref, offset_ref = refs[:3]
        ins = refs[3:]
        refs = (rank_ref, ins[5], head_ref, offset_ref, *ins[:5], *ins[6:])
    n_in = 8 if fp4 else 6
    n_out = 2 if selection == "return" else 1
    prefetch, inputs = refs[:4], refs[4 : 4 + n_in]
    outs, scratch = refs[4 + n_in : 4 + n_in + n_out], refs[4 + n_in + n_out :]
    if not fp4:
        inputs = (*inputs, None, None)
        scratch = (*scratch[:16], None, None, *scratch[16:])
    sel_out = outs[1] if n_out == 2 else None
    if isinstance(inputs[7], str):  # "pk": the hadamard is built in the kernel
        inputs = (*inputs[:7], None)
        kwargs["hadamard_gen"] = True
    return _body(*prefetch, *inputs, outs[0], *scratch, sel_out_ref=sel_out,
                 selection=selection, **kwargs)


def _body(
    # scalar prefetch
    rank_ref,  # [1] this rank
    page_table_ref,  # page key -> physical page
    head_ref,  # [2] zeros: cache-row KV head 0, query-head block 0
    tile_offset_ref,  # [1] zero (read by no index map here)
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
    local_sem,  # DMA [1]
    *,
    axis: str,
    sm_scale: float,
    topk: int,
    interpret: bool,
    scale_row0: int = 0,
    selection: str = "candidates",
    sel_out_ref=None,  # [T, topk] i32, selection "return"
    table_rows=None,
    pair: bool = False,
    merge_t: bool = False,
    probes: frozenset = frozenset(),
    early_send: bool = False,
    tile_send: bool = False,
    hadamard_gen: bool = False,
    static_head: bool = False,
    union_sub: bool = False,
    rows_ahead=None,
    async_in=None,
    cand_fill=None,
    exchange_late: bool = False,
    merge_rank: bool = False,
    key_rows_strided: bool = False,
    lean_select: bool = False,
    merge_ref=None,  # VMEM [2, parts * topk, >= T] f32 (`_merge_parts`)
    stage=None,  # interpret "pes": VMEM [Hl, T, D], [1, tiles, 1, 2 Hl Bq] f32, SMEM [tiles]
    levers: frozenset = frozenset(),
    pages_per_step: int = msa_dcp._SMALL_BATCH_PAGES_PER_STEP,
    step_widths: tuple[int, ...] = msa_dcp.DECODE_STEP_WIDTHS,
    issue_unroll: int = 0,  # `msa_attention_lse._pair_loop`'s (0: its default)
    pair_match: bool = False,  # `msa_attention_lse._pair_loop`'s
):
    """``selection`` (MSA index reuse, `msa_dcp.SELECTIONS`): "candidates"
    as served; "return" also writes the merged selection to `sel_out_ref`
    (a Full layer); "given": `cand_ref` is the merged selection ``[T, topk]``
    int32, the same on both ranks, attended as it is (a Shared layer: no
    candidate exchange, no merge).

    `lean_select` (`fused_attend_and_merge`'s): step 2 by shorter dependent
    chains, the same values: the tokens' table bases broadcast first (off
    the merge's chain), `msa_dcp._merge_kernel_t` on f32 blocks, and
    (without "kr" / "wu") the work list sorting the keys from slot-strided
    loads, each transposed (`msa_attention_lse._work_list_kernel` keys_t)."""
    given = selection == "given"
    num_heads, num_tokens, head_dim = q_ref.shape
    tiles, groups_per_tile, offsets, _ = _layout(num_tokens, topk, pages_per_step)
    max_groups = tiles * groups_per_tile
    union_len = max_groups * pages_per_step
    me = rank_ref[0]
    other = 1 - me
    if rows_ahead is not None and "empty" not in probes:
        # "rp": each first group's table-row window, from its tile's table
        # base, starts copying now (under the barrier and the exchanges);
        # the attention adopts it when the group's pages fit.
        rows_buf, rows_sems, _ = table_rows
        window = pages_per_step * msa_attention_lse._TABLE_ROW
        for d in range(rows_ahead.shape[0]):
            start = rows_ahead[d]

            @pl.when(start >= 0)
            def _ahead(d=d, start=start):
                pltpu.make_async_copy(
                    page_table_ref.at[
                        pl.ds(
                            pl.multiple_of(
                                start + (msa_attention_lse._TABLE_ROW if _MUTATE_RP else 0),
                                msa_attention_lse._TABLE_ROW,
                            ),
                            window,
                        )
                    ],
                    rows_buf.at[pl.ds(d * window, window)],
                    rows_sems.at[d],
                ).start()

    _SC = _Scopes("sc" in probes)
    _SC.enter("x_pre")
    if "empty" in probes:
        _SC.enter("x_empty")
        o_ref[...] = jnp.zeros_like(o_ref)
        if sel_out_ref is not None:
            sel_out_ref[...] = jnp.zeros_like(sel_out_ref)
        _SC.close()
        return
    xin = "noxin" not in probes
    xout = "noxout" not in probes

    # This rank's packed candidates, merged here (ahead of the barrier) from
    # its parts' lists.
    cand_own = cand_ref
    if not given and len(cand_ref.shape) == 3:
        if async_in is not None or cand_fill is not None:
            raise ValueError("candidate parts: not with ai / cs")
        cand_all[me] = _merge_parts(cand_ref, topk, merge_ref)
        cand_own = cand_all.at[me]

    # 1. Both ranks are in the call (their scratch is live); exchange the
    # query heads and the candidates.
    _SC.enter("x_bar")
    # The CPU interpreter runs the ranks in lockstep.
    if not interpret and "nobar" not in probes and not BARRIER_SKIP[0]:
        barrier = _barrier_semaphore()
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id=axis(other, False) if callable(axis) else {axis: other},
            device_id_type=pl.DeviceIdType.MESH,
        )
        if cand_fill is not None:  # local work under the barrier's latency
            cand_fill()
        pl.semaphore_wait(barrier, 1)
    elif cand_fill is not None:
        cand_fill()
    _SC.enter("x_in")
    mine_heads = pl.ds(pl.multiple_of(me * num_heads, num_heads), num_heads)
    theirs = pl.ds(pl.multiple_of(other * num_heads, num_heads), num_heads)
    # The partner's copy of this rank's heads lands in its first block.
    peer_slot = mine_heads
    if early_send:  # partner-first: the partner's heads, then this rank's
        theirs, mine_heads = pl.ds(0, num_heads), pl.ds(num_heads, num_heads)
        peer_slot = theirs
    if not xin:
        q_all[theirs] = q_ref[...]
        if not given:
            cand_all[other] = cand_own[...]

    def send_q():
        _remote(
            q_ref,
            q_all.at[peer_slot],
            send_sem.at[0],
            recv_sem.at[0],
            axis,
            other,
            interpret,
        ).start()

    if xin and not exchange_late:
        send_q()
    if xin and not given:
        _remote(
            cand_own,
            cand_all.at[me],
            send_sem.at[1],
            recv_sem.at[1],
            axis,
            other,
            interpret,
        ).start()
    if xin and exchange_late:  # "qx": behind the candidates the merge waits for
        send_q()
    if async_in is None:
        q_all[mine_heads] = q_ref[...]
        if not given and cand_own is cand_ref:
            cand_all[me] = cand_ref[...]
    else:  # "ai": the inputs are in HBM; local copies beside the remote ones
        in_sems, after_inputs = async_in
        own_q = pltpu.make_async_copy(q_ref, q_all.at[mine_heads], in_sems.at[0])
        own_c = pltpu.make_async_copy(cand_ref, cand_all.at[me], in_sems.at[1])
        own_q.start()
        own_c.start()
    if xin and not given:
        _wait(cand_all.at[other], recv_sem.at[1])
    if async_in is not None:
        own_q.wait()
        own_c.wait()
        after_inputs()

    _SC.enter("x_sel")
    # 2. The global selection, this rank's page keys of it (as
    # `msa_dcp._attend_selected`), and the work list.
    if lean_select:  # the lane broadcast does not then queue behind the merge's transpose
        base = jnp.broadcast_to(base_ref[...], (num_tokens, topk))
    if given:
        sel_ref[...] = cand_ref[...]
    elif "nomerge" in probes:
        sel_ref[...] = cand_all[me][:, topk:].astype(jnp.int32)
    else:
        if merge_rank:
            merge = msa_dcp._merge_kernel_rank_t
        elif merge_t and lean_select:
            merge = functools.partial(msa_dcp._merge_kernel_t, f32_blocks=True)
        else:
            merge = msa_dcp._merge_kernel_t if merge_t else msa_dcp._merge_kernel
        merge(cand_all, sel_ref, topk=topk)
    sel = sel_ref[...]
    if sel_out_ref is not None:
        sel_out_ref[...] = sel
    if not lean_select:
        base = base_ref[...]
    mine = (sel >= 0) & ((sel & 1) == me) & (base >= 0)
    keys = jnp.where(mine, base + (sel >> 1), -1)
    keys_ref[...] = keys
    keys_t = None
    if key_rows_strided:
        # "kr": each tile's keys on one row (slot-major): its slots' rows by
        # sublane-strided loads, side by side.
        key_rows = jnp.concatenate(
            [
                keys_ref[pl.ds(slot, tiles, stride=_BLOCK_Q), :]
                for slot in range(_BLOCK_Q)
            ],
            axis=1,
        )
        if _MUTATE_KR:
            key_rows = key_rows[::-1]
        rows_ref[...] = key_rows
    elif lean_select and not union_sub:
        # The work list's keys transposed: each slot's keys of every tile by a
        # sublane-strided load, transposed on their own and stacked (no lane
        # shifts of the keys into rows).
        tiles_p = -(-tiles // 8) * 8

        def slot_keys(slot):  # [tiles_p, topk], -1 past the tiles
            k = keys_ref[pl.ds(slot, tiles, stride=_BLOCK_Q), :]
            if tiles_p == tiles:
                return k
            return jnp.concatenate(
                [k, jnp.full((tiles_p - tiles, topk), -1, jnp.int32)], axis=0
            )

        keys_t = jnp.concatenate(
            [jnp.transpose(slot_keys(slot)) for slot in range(_BLOCK_Q)], axis=0
        )
    else:
        for t in range(num_tokens):
            tile, slot = divmod(t, _BLOCK_Q)
            rows_ref[tile : tile + 1, slot * topk : (slot + 1) * topk] = keys_ref[
                t : t + 1, :
            ]
    for _ in range(2 if "wl2" in probes else 1):
        for _ in range(2 if "wlk2" in probes else 1):
            msa_attention_lse._work_list_kernel(
                rows_ref,
                work_v,
                block_q=_BLOCK_Q,
                pages_per_step=pages_per_step,
                tiles_per_step=tiles,
                offsets=offsets,
                **({"union_sub": True} if union_sub else {}),
                **({"keys_t": keys_t} if keys_t is not None else {}),
            )
        for _ in range(2 if "sm2" in probes else 1):
            to_smem = pltpu.make_async_copy(work_v, work_s, local_sem.at[0])
            to_smem.start()
            to_smem.wait()
    if "rw2" in probes and table_rows is not None:
        rows_buf, rows_sems, _ = table_rows
        n = min(pages_per_step * 128, page_table_ref.shape[0]) // 128 * 128
        extra = pltpu.make_async_copy(
            page_table_ref.at[pl.ds(0, n)], rows_buf.at[pl.ds(0, n)], rows_sems.at[0]
        )
        extra.start()
        extra.wait()

    _SC.enter("x_att")
    # 3. The served attention body over all the step's tiles in one grid step.
    work = work_s.at[0]
    fp4 = scale_hbm_ref is not None
    fp4_in = (scale_hbm_ref,) if fp4 else ()
    fp4_scratch = (scale_buf_ref, scale_sem_ref) if fp4 else ()
    fp4_rows = {"fp4_rows": (scale_row0, scale_row0 + 1)} if fp4 else {}
    attn_probe = frozenset(
        "k16:" + x for x in ("nop", "nopd", "nos") if x in probes
    )
    # The first groups' page copies (and table rows) start now, as soon as
    # the work list is in SMEM, and the partner's query heads are waited
    # after them: their copy overlaps the merge, the work list and the first
    # pages' (`pair` starts its own; the copy-free probes have none).
    early_copies = (
        _EARLY_FIRST_COPIES
        and not pair
        and not {"noattn", "nopd", "nos"} & probes
    )
    # The partials of the tiles from `split` on (the last real request's is
    # among them while a step has at most _LATE_TILES - 1 padding tiles)
    # signal their own semaphores (4, 5): the earlier tiles' rows merge
    # (step 4) while those copies are in flight. `segs`: (first tile, end
    # tile, partial semaphore, lse semaphore) in merge order. Sends after
    # the whole attention (the default, `pair`) split the same way.
    split = max(tiles - _LATE_TILES, 0) // 2 * 2  # 16-row aligned
    segs = ([(0, split, 2, 3)] if split else []) + [(split, tiles, 4, 5)]

    def seg_rows(t0, t1):
        return pl.ds(t0 * _BLOCK_Q, (t1 - t0) * _BLOCK_Q)

    on_write = None
    if (early_send or tile_send) and xout:

        def send_tile(tile):
            """The partner's half of a tile's rows and the tile's lse row."""
            rows = pl.ds(pl.multiple_of(tile * _BLOCK_Q, _BLOCK_Q), _BLOCK_Q)
            late = tile >= split
            o_sem, lse_sem = jnp.where(late, 4, 2), jnp.where(late, 5, 3)
            src_o = part_o.at[mine_heads if _MUTATE_ES else theirs, rows]
            src_lse = part_lse.at[:, pl.ds(tile, 1)]
            if stage is not None:  # the rows the write hook saw
                src_o, src_lse = stage[0].at[:, rows], stage[1].at[:, pl.ds(tile, 1)]
            _remote(
                src_o,
                recv_o.at[:, rows],
                send_sem.at[o_sem],
                recv_sem.at[o_sem],
                axis,
                other,
                interpret,
            ).start()
            _remote(
                src_lse,
                recv_lse.at[:, pl.ds(tile, 1)],
                send_sem.at[lse_sem],
                recv_sem.at[lse_sem],
                axis,
                other,
                interpret,
            ).start()

        def on_write(tile, part, parts):
            """The partner's half (part 0) of a tile goes to the partner as
            soon as it is stored."""
            if parts == 1 or part == 0:
                send_tile(tile)

    attn_write = on_write
    if interpret:
        # The CPU interpreter's remote copies are collectives over both
        # ranks: they cannot sit in a branch one rank skips (a padding
        # tile's). The same per-tile copies run after the attention.
        attn_write = None
    if interpret and stage is not None and on_write is not None:
        # "pes" (CPU interpret): the write hook (`_pair_loop`'s) copies the
        # rows a send would read into `stage` and counts the tile; the
        # sends after the attention read `stage`, so a hook that ran before
        # its tile's store (or not at all) changes the output, and each
        # tile's count must be 1 at exit.
        stage_o, stage_lse, stage_n = stage
        for t in range(tiles):
            stage_n[t] = 0

        def attn_write(tile, part, parts):
            if parts == 1 or part == 0:
                rows = pl.ds(pl.multiple_of(tile * _BLOCK_Q, _BLOCK_Q), _BLOCK_Q)
                stage_o[:, rows] = part_o.at[theirs][:, rows]
                stage_lse[:, pl.ds(tile, 1)] = part_lse[:, pl.ds(tile, 1)]
                stage_n[tile] = stage_n[tile] + 1

    def attend(first_copies=""):
        """The attention body; `first_copies` "start" only starts the first
        groups' page copies (`msa_attention_lse._kernel`)."""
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
            precision=msa_attention_lse.max_free_levers() | attn_probe | levers,
            table_rows=table_rows,
            pair=pair,
            **({"issue_unroll": issue_unroll} if issue_unroll else {}),
            **({"pair_match": True} if pair_match else {}),
            **({"row_split": 2, "on_write": attn_write} if early_send else {}),
            **({"on_write": attn_write} if tile_send else {}),
            **({"static_head": True} if static_head else {}),
            **({"rows_prefetched": rows_ahead} if rows_ahead is not None else {}),
            **({"first_copies": first_copies} if first_copies else {}),
        )

    if early_copies:
        attend("start")
    if xin:  # with or without "qx": the partner's query heads are first read
        # here; their copy ran under the merge and the work list.
        _wait(q_all.at[theirs], recv_sem.at[0])
    if "noattn" in probes:
        part_o[...] = jnp.zeros_like(part_o)
        part_lse[...] = jnp.zeros_like(part_lse)
    else:
        attend("started" if early_copies else "")
    if on_write is not None and (attn_write is None or stage is not None):
        for t in range(tiles):
            send_tile(t)
    if stage is not None and on_write is not None:
        jax.debug.callback(
            _hooked_once, jnp.stack([stage[2][t] for t in range(tiles)])
        )

    # 4. The partner's heads' partial and every LSE go to the partner (the
    # earlier tiles' and the last ones' on their own semaphores).
    if xout and not (early_send or tile_send):
        for t0, t1, o_sem, lse_sem in segs:
            _remote(
                part_o.at[theirs, seg_rows(t0, t1)],
                recv_o.at[:, seg_rows(t0, t1)],
                send_sem.at[o_sem],
                recv_sem.at[o_sem],
                axis,
                other,
                interpret,
            ).start()
            _remote(
                part_lse.at[:, pl.ds(t0, t1 - t0)],
                recv_lse.at[:, pl.ds(t0, t1 - t0)],
                send_sem.at[lse_sem],
                recv_sem.at[lse_sem],
                axis,
                other,
                interpret,
            ).start()
    _SC.enter("x_out")
    # Per-tile sends ("es" / "et"): the CPU interpreter counts a semaphore in
    # int16 elements and clamps one wait at 32767, so there it waits tile by
    # tile (same bytes; one wait on TPU).
    tiled = interpret and (early_send or tile_send)

    def wait_seg(t0, t1, o_sem, lse_sem):
        """The partner's partials and lse rows of tiles [t0, t1)."""
        _wait_rows(recv_o.at[:, seg_rows(t0, t1)], recv_sem.at[o_sem], tiled)
        _wait(recv_lse.at[:, pl.ds(t0, t1 - t0)], recv_sem.at[lse_sem])

    # The LSE merge (`msa_dcp._merge_partials_kernel`), ranks in order, the
    # tiles before `split` while the last ones' partials are in flight. The
    # lse rows are lane-dense per tile (lane h * Bq + t over the group's
    # heads); this rank's heads are lanes [me * Hl * Bq, (me + 1) * Hl * Bq).
    _SC.enter("x_lse")
    lanes = num_heads * _BLOCK_Q
    own_part = part_o.at[mine_heads]
    if "nolse" in probes:
        if xout:
            for seg in segs:
                wait_seg(*seg)
        for h in range(num_heads):
            o_ref[:, h * head_dim : (h + 1) * head_dim] = own_part[h].astype(o_ref.dtype)
        _SC.close()
        _final_waits(
            q_ref, cand_own, recv_o, part_lse, send_sem, given, xin, xout, tiled, segs
        )
        return
    first = me == 0
    rotate = (hadamard_ref is not None or hadamard_gen) and "nohad" not in probes
    if rotate:
        had = (
            _sylvester(head_dim, o_ref.dtype) if hadamard_gen else hadamard_ref[...]
        )

    def merge_rows(t0, t1):
        """Output rows of tiles [t0, t1)."""
        n = t1 - t0
        own_lse = part_lse[0, t0:t1, 0, :]  # [n, 2 Hl Bq]
        peer_lse = recv_lse[0, t0:t1, 0, :] if xout else own_lse
        if early_send:  # this rank's heads only: own lanes past the partner's,
            # the partner's lanes of them first (`peer_slot`)
            own_lse, peer_lse = own_lse[:, lanes:], peer_lse[:, :lanes]
        lse0 = jnp.where(first, own_lse, peer_lse)
        lse1 = jnp.where(first, peer_lse, own_lse)
        peak = jnp.maximum(lse0, lse1)
        peak = jnp.where(jnp.isinf(peak), 0.0, peak)
        total = peak + jnp.log(jnp.exp(lse0 - peak) + jnp.exp(lse1 - peak))
        weights = []
        for lse in (lse0, lse1):
            w = jnp.exp(lse - total)
            w = jnp.where(w > 0, w, 0.0)
            if not early_send:
                w = jnp.where(first, w[:, :lanes], w[:, lanes:])  # [n, Hl Bq]
            rows = max(8, -(-n // 8) * 8)
            if rows > n:
                w = jnp.concatenate([w, jnp.zeros((rows - n, lanes), w.dtype)], axis=0)
            weights.append(w.T)  # [Hl Bq, rows]: row h * Bq + t, column tile
        r0, r1 = t0 * _BLOCK_Q, t1 * _BLOCK_Q
        for h in range(num_heads):
            cols = []
            for w_t in weights:
                col = jnp.concatenate(
                    [
                        w_t[h * _BLOCK_Q : (h + 1) * _BLOCK_Q, j : j + 1]
                        for j in range(n)
                    ],
                    axis=0,
                )  # [r1 - r0, 1]
                cols.append(jnp.broadcast_to(col, (r1 - r0, head_dim)))
            own = own_part[h, r0:r1].astype(o_ref.dtype).astype(jnp.float32)
            peer = recv_o[h, r0:r1] if xout else part_o.at[theirs][h, r0:r1]
            peer = peer.astype(o_ref.dtype).astype(jnp.float32)
            p0 = jnp.where(first, own, peer)
            p1 = jnp.where(first, peer, own)
            merged = (p0 * cols[0] + p1 * cols[1]).astype(o_ref.dtype)
            if rotate:  # back from the rotated basis
                merged = jnp.dot(merged, had, preferred_element_type=jnp.float32)
                merged = (merged * (1.0 / head_dim)).astype(o_ref.dtype)
            o_ref[r0:r1, h * head_dim : (h + 1) * head_dim] = merged

    for seg in segs:
        if xout:
            wait_seg(*seg)
        merge_rows(seg[0], seg[1])
    _SC.close()
    _final_waits(
        q_ref, cand_own, recv_o, part_lse, send_sem, given, xin, xout, tiled, segs
    )
    if interpret and _CHECK_SEMS:
        # The page-ring semaphores are left out: the CPU interpreter leaves
        # them nonzero for the served (TPU-clean) configurations too, its
        # count for the bit-sized waits differs; the table-row ring, the
        # exchange and local ones count exactly (`rp` in pair mode: 4 x 3072).
        sems = [send_sem, recv_sem, local_sem]
        if table_rows is not None:
            sems.append(table_rows[1])
        vals = []
        for ref in sems:
            for idx in itertools.product(*(range(n) for n in ref.shape)):
                vals.append(pl.semaphore_read(ref.at[idx]))
        jax.debug.callback(_sems_at_exit, jnp.stack(vals))


def _hooked_once(counts):
    """Test hook ("pes", interpret): the write hook ran once per tile."""
    import numpy as np

    counts = np.asarray(counts)
    if (counts != 1).any():
        raise AssertionError(f"write hook calls per tile: {counts.tolist()}")


def _sems_at_exit(vals):
    """Test hook (`_CHECK_SEMS`): every DMA semaphore is back to 0 at exit."""
    import numpy as np

    vals = np.asarray(vals)
    _SEM_LOG.append(vals)
    if vals.any():
        raise AssertionError(f"DMA semaphores nonzero at exit: {vals.tolist()}")


class _Scopes:
    """Probe "sc": consecutive named scopes (Mosaic trace regions with
    --xla_enable_custom_call_region_trace); a no-op otherwise."""

    def __init__(self, on):
        self.on, self.cur = on, None

    def enter(self, name):
        self.close()
        if self.on:
            self.cur = jax.named_scope(name)
            self.cur.__enter__()

    def close(self):
        if self.cur is not None:
            self.cur.__exit__(None, None, None)
            self.cur = None


def _wait_rows(ref, sem, tiled):
    """`_wait` of ``ref [H, T, D]``, tile by tile when `tiled`."""
    if not tiled:
        _wait(ref, sem)
        return
    for t in range(ref.shape[1] // _BLOCK_Q):
        _wait(ref.at[:, pl.ds(t * _BLOCK_Q, _BLOCK_Q)], sem)


def _final_waits(
    q_ref, cand_ref, recv_o, part_lse, send_sem, given, xin=True, xout=True,
    tiled=False, segs=None,
):
    """This rank's sends are done (their buffers outlive the call). `segs`:
    the partials' (first tile, end tile, partial semaphore, lse semaphore)."""
    if xin:
        _wait(q_ref, send_sem.at[0])
    if xin and not given:
        _wait(cand_ref, send_sem.at[1])
    if xout:
        tiles = part_lse.shape[1]
        for t0, t1, o_sem, lse_sem in segs or [(0, tiles, 2, 3)]:
            rows = pl.ds(t0 * _BLOCK_Q, (t1 - t0) * _BLOCK_Q)
            _wait_rows(recv_o.at[:, rows], send_sem.at[o_sem], tiled)
            _wait(part_lse.at[:, pl.ds(t0, t1 - t0)], send_sem.at[lse_sem])


def _check_stacked(kv_stack, scale_stack, row0, layer, share, kv_heads):
    """`layer=` checks: the stacks' ranks, and for a static `layer` that the
    static scale row0 is that layer's (``2 * kv_heads * (layer % share)``).
    Returns the scale share."""
    if share is None:
        share = msa_fp4.layers_per_scale_page(kv_heads)
    if kv_stack.ndim != 5 or (scale_stack is not None and scale_stack.ndim != 4):
        raise ValueError(
            f"layer=: kv [L, pages, rows, 4, W] / scales [L / share, pages, R, S] stacks, got "
            f"{kv_stack.shape} / {None if scale_stack is None else scale_stack.shape}"
        )
    stacked_ops.check_dtype(jnp.float32, scale_stack)
    if isinstance(layer, int) and scale_stack is not None:
        if row0 != 2 * kv_heads * (layer % share):
            raise ValueError(f"layer {layer}: scale row0 {row0}, want {2 * kv_heads * (layer % share)}")
        if layer // share >= scale_stack.shape[0] or layer >= kv_stack.shape[0]:
            raise ValueError(f"layer {layer} past the stacks {kv_stack.shape[0]} / {scale_stack.shape[0]}")
    return share


@dataclasses.dataclass(frozen=True)
class FusedParts:
    """fused_attend_and_merge(parts=True): the body, its operands (the first num_sp are the scalar-prefetch ones)
    with their memory spaces, and its scratch, for running it inside another kernel (kernels/experimental/mkb)."""
    kern: object
    num_sp: int
    operands: tuple
    in_specs: tuple
    out_shape: object
    scratch: tuple
    vmem_limit: int
    collective_id: int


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
    from_scores: dict | None = None,
    parts: bool = False,
    layer: jax.Array | int | None = None,
    scale_share: int | None = None,
    no_pair: bool = False,
    lean_select: bool = False,
    table_in_smem: bool = False,
    issue_unroll: int = 0,
    pair_match: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """`no_pair`: the step runs without "pair" (its "pes" becomes "et"), the
    rest of `effective_opt` as is (same values: pair mode only schedules two
    tiles' bodies together).

    `lean_select`: `_body`'s (the same values by shorter dependent chains;
    the c32 split layer's and the whole-step program's,
    kernels/experimental/mkb/c32_layer.py and ws_period.py).

    `table_in_smem`: the page table is a scalar (SMEM) operand even with
    OPT "rows" (no table rows streamed per page group), for a parent that
    keeps the table in SMEM across many calls (ws_period.py). The same
    pages: bitwise.

    `issue_unroll` (with OPT "pair"; 0: the default 4, or 8): page copies a
    page group's issue loop starts per iteration
    (`msa_attention_lse._pair_loop`). The same copies: bitwise.

    `pair_match` (with OPT "pair"): a pair of tiles runs as one body only when
    both use the same width body, else tile by tile at their own widths
    (`msa_attention_lse._pair_loop`). The same per-tile softmax: bitwise.

    `layer` (`kernels.stacked`): `kv_cache` is an ``[L, ...]`` stack read
    at row `layer` in place, and `scale_cache` (or its `SharedScales` view,
    static row0 as for that layer alone) an ``[L / scale_share, ...]`` stack
    read at row ``layer // scale_share`` (`scale_share` default
    `msa_fp4.layers_per_scale_page` of one KV head: 4); one compiled call
    for every layer, `layer` may be traced. With `parts`, the returned kern
    takes the layer index as its last scalar operand (``num_sp`` counts it)
    and indexes the stacks itself.

    `from_scores` (``init_blocks``, ``local_blocks``, ``depth``; with
    OPT "pk"): `candidates` is this rank's block scores ``[T, 1, P]``; the
    call runs `msa_dcp.decode_candidates_packed`'s kernel itself, between
    its barrier signal and wait, in place of the separate candidates call
    (the same picks: bitwise).

    `msa_dcp.attend_and_merge` (DCP 2, one KV head; any of
    `msa_dcp.SELECTIONS`: "return" also returns the merged selection
    ``[T, 1, topk]`` int32, "given" takes it as `candidates`) in one Pallas call: the same arguments inside a ``shard_map`` over
    `axis`, this rank's head-major ``q [Hl, T, D]`` (rotated, with the
    `scale_cache` and `hadamard` of a 4-bit cache) and packed ``candidates
    [T, 2 * topk]`` (or ``[parts, T, 2 * topk]``: packed lists over disjoint
    blocks, merged in the call as `msa_dcp.split_merge` merges them; OPT "ai"
    merges them in XLA first) -> its heads' merged (unrotated) output ``[T, Hl * D]``,
    bitwise equal to the unfused program's (`fused_opt` "pv1" / "g32": f32
    rounding apart)."""
    if dcp != 2:
        raise ValueError(f"the fused DCP attention pairs two ranks, got dcp={dcp}")
    if selection not in msa_dcp.SELECTIONS:
        raise ValueError(f"selection must be one of {msa_dcp.SELECTIONS}, got {selection!r}")
    num_heads, num_tokens, head_dim = q.shape
    if num_tokens % _BLOCK_Q or num_tokens > MAX_TOKENS:
        raise ValueError(
            f"{num_tokens} rows: need a multiple of {_BLOCK_Q} up to {MAX_TOKENS}"
        )
    scale_cache, scale_row0 = msa_fp4.split_scales(scale_cache)
    kv_stack, scale_stack = kv_cache, scale_cache
    if layer is not None:  # shapes below are a layer's
        scale_share = _check_stacked(kv_cache, scale_cache, scale_row0, layer, scale_share, 1)
        kv_cache, scale_cache = (stacked_ops.layer_view(c) for c in (kv_stack, scale_stack))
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
    opt = effective_opt(num_tokens)
    if no_pair:  # "pes" rides on "pair"; the items pair mode dropped stay off
        # "pes" asks for early partial sends; unpaired, those are "et"'s
        # (the same copies and semaphores).
        early = {"et"} if {"pair", "pes"} <= opt else set()
        opt = (opt - {"pair", "pes"}) | early
    pages_per_step, step_widths = _groups(opt)
    tiles, _, _, length = _layout(num_tokens, topk, pages_per_step)
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    group_heads = 2 * num_heads
    rows = group_heads * _BLOCK_Q
    ring = 1 + (msa_attention_lse._FP4_PREFETCH if scale_cache is not None else 1)
    probes = probe()
    pair = "pair" in opt
    if "sh" in opt and kv_cache.shape[-1] != 2 * head_dim:
        raise ValueError(f"{FUSED_OPT_ENV}: sh needs one KV head in the cache rows")
    if from_scores is not None and "cs" not in opt and "cs" in fused_opt():
        raise ValueError(f"{FUSED_OPT_ENV}: scores in, but cs is off for this step")
    if pair:  # `_pair_loop`: two running groups + two in flight
        ring = 4
    table = page_table_lib.prefetch(block_tables, kv_cache.shape[0])
    rows_short = table.shape[0] % msa_attention_lse._TABLE_ROW
    stream_rows = (
        "rows" in opt and not table_in_smem
        and not (rows_short and page_table_lib.is_packed(table))
    )
    if stream_rows and rows_short:
        table = jnp.pad(table, (0, msa_attention_lse._TABLE_ROW - rows_short))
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
    packed = "pk" in opt
    window = pages_per_step * msa_attention_lse._TABLE_ROW
    rows_ahead = (
        ring
        if "rp" in opt
        and packed
        and stream_rows
        and not page_table_lib.is_packed(table)
        and table.shape[0] >= window
        else 0
    )
    if "rp" in opt and not rows_ahead:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).warning_once(
            "%s: rp is off (needs pk, rows, an unpacked table of >= one window)",
            FUSED_OPT_ENV,
        )
    ahead = []
    for d in range(rows_ahead):
        if d < tiles:
            b = base[d * _BLOCK_Q]
            start = jnp.minimum(b // msa_attention_lse._TABLE_ROW * msa_attention_lse._TABLE_ROW, table.shape[0] - window)
            ahead.append(jnp.where(b >= 0, start, -1))
        else:
            ahead.append(jnp.asarray(-1, jnp.int32))
    async_inputs = "ai" in opt
    if async_inputs and not (packed and selection == "candidates" and not probes):
        raise ValueError(f"{FUSED_OPT_ENV}: ai needs pk and selection candidates")
    if from_scores is not None and not (packed and selection == "candidates"
                                         and not async_inputs):
        raise ValueError("from_scores needs OPT pk (not ai) and selection candidates")
    if candidates.ndim == 3 and selection != "given" and async_inputs:
        # "ai" copies the candidates from HBM: the parts merge here.
        candidates = msa_dcp.merge_packed_candidates(candidates.astype(jnp.float32), topk)
    # From scores ("cs"), `candidates` is the block scores [T, 1, P], 3-D too:
    # never parts (`takes_parts` keeps "ip" off with "cs").
    parts_build = (
        candidates.ndim == 3 and selection != "given" and from_scores is None
    )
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
    tile_send = ("et" in opt or ("pes" in opt and pair)) and "es" not in opt
    # "pes" in the CPU interpreter: the write hook's rows (`_body` `stage`).
    stage_build = interpret and pair and tile_send and "noxout" not in probes
    stage_scratch = (
        [
            pltpu.VMEM((num_heads, num_tokens, head_dim), jnp.float32),
            pltpu.VMEM((1, tiles, 1, rows), jnp.float32),
            pltpu.SMEM((tiles,), jnp.int32),
        ]
        if stage_build
        else []
    )
    if packed:
        num_sp = 1 if stream_rows else 2
        in_specs = (
            [hbm if async_inputs else vmem]
            + [hbm if (async_inputs or from_scores is not None) else vmem]
            + [hbm if async_inputs else vmem]
            + ([vmem] if from_scores is not None else [])
            + ([hbm] if stream_rows else [])
            + ([hbm, hbm] if fp4 else [hbm])
        )
        pk_scratch = [pltpu.VMEM((num_tokens, 1), jnp.int32)] * 3
        if async_inputs:
            pk_scratch += [
                pltpu.VMEM((num_tokens, 3), jnp.int32),
                pltpu.SemaphoreType.DMA((3,)),
            ]
        if from_scores is not None:
            num_cols = candidates.shape[-1]
            if not msa_dcp.slot_candidates_supported(num_cols, topk, from_scores["depth"]):
                raise ValueError(f"from_scores: {num_cols} columns not supported")
            if num_tokens > msa_dcp._SLOT_ROWS:
                raise ValueError("from_scores: one 128-row block at most")
            chunks = num_cols // msa_dcp._SLOT_CHUNK
            pk_scratch += [
                pltpu.VMEM((num_tokens, 2 * topk), jnp.float32),  # own candidates
                pltpu.VMEM((chunks, msa_dcp._SLOT_ROWS, msa_dcp._SLOT_CHUNK), jnp.float32),
                pltpu.VMEM((1, num_cols, msa_dcp._SLOT_ROWS), jnp.float32),
                pltpu.VMEM((1, 2, topk, msa_dcp._SLOT_ROWS), jnp.float32),
                pltpu.VMEM((1, 2, topk, msa_dcp._SLOT_ROWS), jnp.int32),
                pltpu.SemaphoreType.DMA((chunks,)),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
            ]
    else:
        num_sp = 3 if stream_rows else 4
        in_specs = (
            [vmem] * 5
            + ([hbm] if stream_rows else [])
            + ([hbm, hbm, vmem] if fp4 else [hbm])
        )
        pk_scratch = []
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=num_sp + (layer is not None),
        grid=(1,),
        in_specs=in_specs,
        out_specs=(vmem, vmem) if selection == "return" else vmem,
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
            pltpu.SemaphoreType.DMA((1,)),
            *rows_scratch,
            *pk_scratch,
            *parts_scratch,
            *stage_scratch,
        ],
    )
    out_shape = jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), q.dtype)
    if selection == "return":
        out_shape = (out_shape, jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32))
    if selection == "given":
        cand_in = candidates.reshape(num_tokens, topk).astype(jnp.int32)
    else:
        cand_in = candidates.astype(jnp.float32)
        if from_scores is not None:
            cand_in = cand_in.reshape(num_tokens, candidates.shape[-1])
    kern = functools.partial(
            _kernel_packed if packed else _kernel,
            **({"rows_ahead": rows_ahead} if rows_ahead else {}),
            **({"async_inputs": True} if async_inputs else {}),
            **(
                {"from_scores": dict(block_size=block_size, topk=topk, dcp=dcp, **from_scores)}
                if from_scores is not None
                else {}
            ),
            fp4=fp4,
            selection=selection,
            **({"parts_build": True} if parts_build else {}),
            rows=stream_rows,
            pair=pair,
            **({"issue_unroll": issue_unroll} if issue_unroll else {}),
            **({"pair_match": True} if pair_match else {}),
            merge_t="mt" in opt,
            **({"exchange_late": True} if "qx" in opt else {}),
            **({"merge_rank": True} if "rk" in opt else {}),
            **({"key_rows_strided": True} if "kr" in opt else {}),
            **({"lean_select": True} if lean_select else {}),
            **({"early_send": True} if "es" in opt else {}),
            **({"tile_send": True} if tile_send else {}),
            **({"stage_build": True} if stage_build else {}),
            **({"static_head": True} if "sh" in opt else {}),
            **({"union_sub": True} if "wu" in opt else {}),
            **({"probes": probes} if probes else {}),
            levers=_body_levers(opt),
            pages_per_step=pages_per_step,
            step_widths=step_widths,
            axis=axis,
            sm_scale=sm_scale,
            topk=topk,
            interpret=interpret,
            **({"scale_row0": scale_row0} if scale_row0 else {}),
        )
    operands = (
        (
            jnp.concatenate(
                [rank, jnp.zeros((3,), jnp.int32)]
                + ([jnp.stack(ahead).astype(jnp.int32)] if ahead else [])
            ),
            *(() if stream_rows else (table,)),
            q,
            cand_in,
            jnp.stack([local_page, local_limit, base], axis=1).astype(jnp.int32),
            *(
                (
                    jnp.pad(
                        pos, (0, msa_dcp._SLOT_ROWS - num_tokens), constant_values=-block_size
                    )[None].astype(jnp.int32),
                )
                if from_scores is not None
                else ()
            ),
            *((table,) if stream_rows else ()),
            kv_stack,
            *((scale_stack,) if fp4 else ()),
        )
        if packed
        else (
            rank,
            *(() if stream_rows else (table,)),
            jnp.zeros((2,), jnp.int32),
            jnp.zeros((1,), jnp.int32),
            q,
            cand_in,
            local_page[:, None],
            local_limit[:, None],
            base[:, None],
            *((table,) if stream_rows else ()),
            kv_stack,
            *((scale_stack, hadamard.astype(q.dtype)) if fp4 else ()),
        )
    )
    if layer is not None:
        # The layer index is the last scalar operand; the body sees kv / scale stacks at their rows.
        kv_at = len(operands) - num_sp - (1 + fp4 * (1 if packed else 2))
        stacked_at = (kv_at, kv_at + 1) if fp4 else (kv_at,)
        kern = stacked_ops.layer_kernel(kern, num_sp, stacked_at, {kv_at + 1: scale_share})
        operands = (*operands[:num_sp], stacked_ops.layer_index(layer), *operands[num_sp:])
        num_sp += 1
    if parts:
        return FusedParts(kern=kern, num_sp=num_sp, operands=operands, in_specs=tuple(in_specs),
                          out_shape=out_shape, scratch=tuple(grid_spec.scratch_shapes),
                          vmem_limit=_VMEM_LIMIT_BYTES, collective_id=_COLLECTIVE_ID)
    res = tight_vmem.pallas_call(
        kern,
        grid_spec=grid_spec,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            collective_id=(
                None if {"empty", "nobar"} & probes else _COLLECTIVE_ID
            ),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=_INTERPRET if interpret else False,
        name="minimax_m3_msa_dcp_fused_decode",
    )(*operands)
    if selection == "return":
        out, sel = res
        return out, sel[:, None, :]
    return res
