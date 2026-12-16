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
"""Stage B: `QSAFullBlock` with the indexer in-kernel (no selection input).

Per QSA layer, after the stage-A projection:

  iq      = index_query(mixed @ W_idx)                      4 heads x 128, every row
  scores  = per request: its compressed keys DMA'd into VMEM, `score_rows` on the MXU
  ids     = exact top-K per row (`indexer.thresholds` + `compact_row`), lane-major ->
  SMEM
  pages   = ids + the row's partial group (if `len % 4`), kv_len = 4 min(n_vis, K) + len
  % 4
  attn    = `attend_row(table=...)` (group ids -> pool micro-pages via the main table at
  DMA issue)

Rows are grouped by request, `ex.T` verify rows each (MTP verify). Prototype key layout:
`qsa_ck [requests, max_groups, 128]` BF16, contiguous per request (the served cache is
paged;
see DESIGN.md). Groups completed during this step are stage C.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import MICRO, attend_row
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32
from vllm_torchtpu.megakernel.core.ops import round_bf16 as rnd
from vllm_torchtpu.megakernel.core.spec import (
    ExtraInput,
    ScratchReq,
    SmallField,
    StateDecl,
    WeightDecl,
)

from . import indexer as ix
from .qsa_full import OFFSET, POOL, ROPE, SCALES, QSAFullBlock

CK = "qsa_ck"
CKTAB = "qsa_cktab"  # [requests, max_groups // 32] kernel pages of the FP8 carrier
GPK = 32  # groups per compressed-key kernel page
NVIS = "qsa_nvis"  # [M] complete groups visible per row (len // 4)
TAIL = "qsa_tail"  # [M] tokens of the row's partial group (len % 4)
MTAB = "qsa_mtab"  # [requests, pages_per_seq] main-pool page table
IDX_W = "idx_w"
DBG_IQ = (
    "qsa_dbg_iq"  # debug outputs: the kernel's index queries and selected ids per layer
)
DBG_IDS = "qsa_dbg_ids"
UNION_SLOTS = 3  # attention ring slots with `union_attn`
IDX_N = 4 * ix.IDX_DIM + ix.IDX_DIM  # 512 query + 128 raw-key columns


class QSAFullIndexedBlock(QSAFullBlock):
    """`QSAFullBlock` + in-kernel indexer and selection."""

    def __init__(
        self,
        *,
        max_groups: int,
        pages_per_seq: int,
        debug: bool = False,
        carrier: str = "",
        ck_width: int = 256,
        chunk_pages: int = 32,
        manager_pages: int = 0,
        ck_lanes: int = 0,
        n_layers: int = 0,
        hbm_tables: bool = False,
        per_request_scores: bool = False,
        bounded_chunks: bool = False,
        shard_index: bool = False,
        union_attn: bool = False,
        union_stats: bool = False,
        union_phys: bool = False,
        loop_requests: bool = False,
        dcp: int = 1,
        compressed_dcp: bool = False,
        skip_rowcompact: bool = False,
        fast_thr: bool = False,
        skip_idle: bool = False,
        small_batch: bool = False,
        async_dma: bool = False,
        xmerge: bool = False,
        xreq_prefetch: int = 0,
        thr_fast: str = "",
        union_split: int = 0,
        **kw: Any,
    ) -> None:
        """`carrier`: "" = prototype contiguous keys `[requests, max_groups, 128]`;
        "fp8" = the
        served FP8 carrier `[kernel_pages, 16, 4, ck_width]` (32 groups per kernel page,
        two BF16
        keys per carrier row), paged by `qsa_cktab [requests, max_groups // 32]` and
        streamed
        `chunk_pages` pages per chunk; "bf16" = its BF16 view `[kernel_pages, 16, 2,
        ck_width]`
        (CPU interpret: same layout, no in-kernel bitcast). `manager_pages` > 0:
        `qsa_cktab` holds
        manager pages of that many contiguous kernel pages (served 1664-token pages: 13)
        and each
        is one DMA (P4: per-kernel-page DMAs are issue-bound); `ck_lanes` = 128 reads
        only the
        real lanes of each carrier row. `n_layers` > 0: per-QSA-layer metadata — the
        main-pool and
        key tables are `[n_layers * requests, …]` (row = layer ordinal * requests +
        request) and the
        head-pair offset `[n_layers]`, as the served pool packs layers into shared
        pages.
        `hbm_tables`: the key and main page tables stay in HBM and each QSA layer's rows
        are
        copied into SMEM windows `[requests, …]` at the layer's start (served contexts
        up to
        262K tokens: all layers' tables do not fit SMEM). `per_request_scores`: the
        score
        scratch holds one request's `T` rows (`[T, max_groups]` F32), selected before
        the next
        request is scored (an all-rows buffer is 16 MiB at 64 rows and 64K groups).
        `bounded_chunks`: each request streams only the key chunks its rows can see
        (`ceil(n_vis / chunk groups)`, at least 1) instead of all `max_groups`; scores
        past a
        row's `n_vis` are stale and masked by the selection. `shard_index` (needs
        `per_request_scores`): each rank scores and selects only its own contiguous run
        of
        `ceil(requests / R)` requests, then the ranks exchange the selected ids, lengths
        and
        `g_a` flags so every rank attends every row (in-kernel remote DMA, int32:
        exact).
        `union_attn` (needs `per_request_scores`): each request's verify rows attend one
        union of
        their selections, streamed once (`union_attn.attend_request`). `union_stats`
        (needs
        `union_attn`): per QSA layer and request, output `qsa_union_stats` lanes `[union
        groups,
        sum of the rows' groups, max row groups, rows with groups]` (int32), read by the
        runner
        outside the graph to measure how much a request's rows share. `union_phys`
        (needs
        `union_attn`, `hbm_tables`): each request's union ids are turned into physical
        micro-page
        ids by one vector pass before its tile loop (`union_attn.physical_ids`), so
        every copy
        issues from one SMEM load instead of the ids -> table chain (same addresses).
        `loop_requests` (needs
        `per_request_scores`): the per-request work of a QSA layer (completed group, key
        streaming and scores, selection, recent tile) runs in a `fori_loop` over
        requests instead
        of a Python loop, so the kernel body, and its compile time, does not grow with
        the
        bucket's request count. `dcp` = 2 (VLLM_TPU_QSA_MAIN_KV_DCP, needs
        `union_attn`): the
        main KV is split by token over TP rank pairs (`me`, `me ^ 1`; owner `(t // B) %
        2`, one
        table column = `2 B` tokens); each rank attends both ranks' heads over the
        groups it owns
        and the pair combines the partials by LSE (`QSAFullStepBlock`). `compressed_dcp`
        (VLLM_TPU_QSA_COMPRESSED_DCP, needs `dcp` = 2 and the carrier with
        `bounded_chunks`):
        the compressed keys are split the same way (group `g` on rank `(g // gpp) % 2`,
        `gpp` =
        groups per pool block; `qsa_cktab` lists a rank's own pages in local order).
        Both ranks
        of a pair score the same request, each over its own groups, swap their halves of
        the
        scores (in-kernel remote DMA, F32 bits: exact) and select over the whole set;
        with
        `shard_index` the requests are sharded over pairs."""
        super().__init__(**kw)
        assert max_groups % 1024 == 0, max_groups  # whole (8, 128) score tiles per row
        self.max_groups, self.pps, self.debug = max_groups, pages_per_seq, debug
        self.carrier, self.ck_width = carrier, ck_width
        self.mp, self.ck_lanes = manager_pages, ck_lanes or ck_width
        self.n_layers = n_layers
        self.hbm_tables, self.per_request_scores = hbm_tables, per_request_scores
        self.bounded_chunks = bounded_chunks
        self.shard_index = shard_index
        assert not shard_index or per_request_scores, (
            "the sharded indexer selects per request"
        )
        self.union_attn = union_attn
        assert not union_attn or per_request_scores, "the union is built per request"
        # `skip_rowcompact` (VLLM_TPU_MK_UNION_SKIP_ROWCOMPACT, `union_attn=True`):
        # skip SMEM `qi_ids` DMAs and (when not `debug`) drop VMEM `qi_id`, skip
        # per-row `compact_row`, and shrink the sharded selection exchange row width
        # 5x (`W = 640 -> 128`). For `compressed_dcp=False`, `union_lean=True`
        # strictly supersedes this by folding `qsa_selx` into the union exchange.
        self.skip_rowcompact = bool(skip_rowcompact) and bool(union_attn)
        # `fast_thr` (VLLM_TPU_MK_INDEXER_FAST_THR, exact): radix-4 packed thresholds
        # (`indexer.thresholds(..., fast=True)`, 16 S-reductions via 10-bit counters)
        # and T=1 / bounded `compact_union`.
        self.fast_thr = bool(fast_thr)
        # `skip_idle` (needs `loop_requests`; VLLM_TPU_MK_WHOLE_SKIP_IDLE / MK draft):
        # the stage-C request loops stop after the last live request (context > 0), so
        # the idle request slots of a tile do no work. Their outputs are left unwritten:
        # the cache writer and the caller read only live requests.
        self.skip_idle = bool(skip_idle)
        assert not self.skip_idle or loop_requests, "skip_idle bounds the request loops"
        # `async_dma` (VLLM_TPU_MK_QSEL_ASYNC, stage C): selection-path DMAs to distinct
        # destinations (row ids into SMEM, the new group's loads / stores) issued
        # together and waited once instead of in start-wait pairs. Same bytes.
        self.async_dma = bool(async_dma)
        # `xreq_prefetch` (VLLM_TPU_MK_QSA_XREQ_PREFETCH, stage C), bit 1 (needs
        # `loop_requests`): the request loop's own loads (raw ring row, RoPE row, recent
        # tile's pool rows) are issued before the loop, one bank per request. Exact.
        # Bit 0 (the union tile stream across requests) is not ported.
        assert not int(xreq_prefetch) & 1, (
            "xreq_prefetch bit 0 (cross-request union tile stream) is not ported"
        )
        self.xreq_loads = bool(int(xreq_prefetch) & 2) and bool(loop_requests)
        # `thr_fast` (VLLM_TPU_MK_QSA_THR_FAST; exact): the full-scan selection's
        # thresholds skip the id passes unless a tie is truncated (t), stop the value
        # passes once the count at `lo` is exactly the budget (e, from bit 19, 2 passes
        # per trip), and scan only the smallest static score-row tier {S/2, 3S/4, S}
        # that holds the visible groups, for the thresholds (h), the row compaction (c)
        # or both (r); "2": tiers S/2, S only. "1" = "ter2"; "" / "0" = off.
        fast = str(thr_fast or "")
        fast = "ter2" if fast == "1" else "" if fast == "0" else fast
        assert set(fast) <= set("tehcr2"), thr_fast
        self.thr_kw: dict[str, Any] = {}
        if "t" in fast:
            self.thr_kw["tie_skip"] = True
        if "e" in fast:
            self.thr_kw["early_exit"] = (19, 2)
        self.thr_tiers = "r" in fast or "h" in fast
        self.cmp_tiers = "r" in fast or "c" in fast
        self.tier_two = "2" in fast
        self.small_batch = bool(small_batch)
        self.dcp = max(int(dcp), 1)
        assert self.dcp in (1, 2), dcp
        assert self.dcp == 1 or union_attn, (
            "main-KV DCP is implemented on the union path"
        )
        self.compressed_dcp = compressed_dcp
        # `union_split` = S in (2, 4) (VLLM_TPU_MK_QSA_UNION_SPLIT, stage C; needs
        # `union_attn`, no main-KV DCP): the S ranks of an aligned group (`me ^ j`,
        # j < S; they share one KV head and each holds all of it) split every
        # request's union tiles into S runs (`union_attn.split_tiles`); each attends
        # every group rank's heads over its run and the group combines the partials by
        # LSE, as main-KV DCP does over its token halves. 0 = off.
        self.union_split = int(union_split) if int(union_split) > 1 else 0
        assert self.union_split in (0, 2, 4), union_split
        assert not self.union_split or (union_attn and self.dcp == 1), (
            "union split: union attention over an unsplit main KV"
        )
        # `xmerge` (VLLM_TPU_MK_QSA_XMERGE; `shard_index` + `union_attn`, not
        # `compressed_dcp`, stage C): the selection rows and the union of each request
        # go out in one all-gather per QSA layer (`_exchange_merged`) instead of two.
        # Both payloads are ready at the same point and copied as int32, so every rank
        # receives the same bytes. Off where it does not apply.
        self.xmerge = (
            bool(xmerge)
            and bool(shard_index)
            and bool(union_attn)
            and not compressed_dcp
        )
        assert not compressed_dcp or (
            self.dcp == 2 and carrier and per_request_scores and bounded_chunks
        ), "compressed-key DCP: pair split, carrier keys, per-request bounded scores"
        if union_attn:
            # The union path's scratch (codes, union ids, compaction) pushed the 16-row
            # kernel past scoped VMEM (62.6 of 62.1 MiB; with loop_requests' row copies
            # and 4 slots still 62.21); a 3-slot ring (2 tiles in flight) keeps
            # a
            # request's union stream ahead of its reads.
            self.slots = min(self.slots, UNION_SLOTS)
        self.union_stats = union_stats
        assert not union_stats or union_attn, "the stats count the union"
        self.union_phys = union_phys
        assert not union_phys or (union_attn and hbm_tables), (
            "phys ids: union over HBM tables"
        )
        self.loop_requests = loop_requests
        assert not loop_requests or per_request_scores, (
            "the request loop selects per request"
        )
        self.chunk_pages = chunk_pages if carrier else max_groups // GPK
        assert (max_groups // GPK) % self.chunk_pages == 0, (
            max_groups,
            self.chunk_pages,
        )
        assert (self.chunk_pages * GPK) % 128 == 0 and (max_groups // 128) % 8 == 0
        assert not self.mp or self.chunk_pages % self.mp == 0
        assert not compressed_dcp or self.n_chunks % self.dcp == 0, self.n_chunks

    @property
    def n_chunks(self) -> int:
        return self.max_groups // GPK // self.chunk_pages

    def _active_nreq(self, ex: ExecSpec) -> int:
        """Compile-time active request count (`<= MB // T` under `small_batch`)."""
        nreq = ex.MB // ex.T
        if self.small_batch and nreq > ex.NS:
            return max(1, ex.NS)
        return nreq

    def _active_rows(self, ex: ExecSpec) -> int:
        """Compile-time active verify row count (`<= MB` under `small_batch`)."""
        if self.small_batch and ex.B < ex.MB:
            return max(ex.T, ex.B)
        return ex.MB

    # ------------------------------------------------- compressed-key DCP
    # (`compressed_dcp`)
    # Score layout: rank r's own groups, in local order, fill chunks [r * NC / D, (r +
    # 1) * NC / D)
    # of `qi_s`; so score position p holds group `_cdcp_gid(p)` and each half is
    # ascending.
    def _cdcp_gpp(self, ctx: Any) -> int:
        """Groups per pool block: the unit of the owner rule `(g // gpp) % D`."""
        return ctx.extra[POOL].shape[1] // MICRO

    def _cdcp_local_nv(self, ctx: Any, nv: Any, rk: Any) -> Any:
        """How many of rank `rk`'s own groups are among the first `nv` (its visible
        prefix)."""
        gpp, D = self._cdcp_gpp(ctx), self.dcp
        return (nv // (D * gpp)) * gpp + jnp.clip(nv % (D * gpp) - rk * gpp, 0, gpp)

    def _cdcp_gid(self, ctx: Any, p: Any) -> Any:
        """Group id at score position `p` (`cp_local_to_global` of the half's local
        index)."""
        gpp, D, Gh = self._cdcp_gpp(ctx), self.dcp, self.max_groups // self.dcp
        loc = jax.lax.rem(p, Gh)
        return (loc // gpp) * (D * gpp) + (p // Gh) * gpp + jax.lax.rem(loc, gpp)

    def outputs(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        out = super().outputs(g, ex)
        if self.debug:
            out += [
                StateDecl(DBG_IQ, (ex.MB, 4 * ix.IDX_DIM), F32, "w"),
                StateDecl(DBG_IDS, (ex.MB, 1, self.budget), I32, "w"),
            ]
        return out

    def host_update_states(self, g, ex, pos, states, raw_outputs):  # noqa: ANN001
        out = super().host_update_states(g, ex, pos, states, raw_outputs)
        if self.debug:
            out.update({k: raw_outputs[k] for k in (DBG_IQ, DBG_IDS)})
        return out

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        # Declaration order is the stream's consumption order: qkvg, idx_w, then o_proj.
        qkvg, o_proj = super().weights(g, ex)
        return [qkvg, WeightDecl(IDX_W, K=g.H, N=IDX_N, dtype=BF16), o_proj]

    def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
        return super().smalls(g, ex) + [SmallField("qsa_iqn", ix.IDX_DIM)]

    def meta_rows(self, ex: ExecSpec) -> int:
        """Rows of the per-request tables: requests, times the QSA layers if
        per-layer.
        """
        return ex.MB // ex.T * max(1, self.n_layers)

    def row_base(self, ctx: Any, l: Any) -> Any:  # noqa: E741
        """This layer's first table row (0 without per-layer metadata)."""
        if not self.n_layers:
            return 0
        return ctx.stream.sp.module_ord(l, self.name) * (ctx.ex.MB // ctx.ex.T)

    def table_shape(self, ex: ExecSpec, cols: int) -> tuple[int, ...]:
        """`[rows, cols]` SMEM tables, or `[layers, requests, cols]` with
        `hbm_tables`.
        """
        if self.hbm_tables:
            return (max(1, self.n_layers), ex.MB // ex.T, cols)
        return (self.meta_rows(ex), cols)

    def tab_base(self, ctx: Any, l: Any) -> Any:  # noqa: E741
        """First row of this layer's tables in the refs `tables` returns."""
        return 0 if self.hbm_tables else self.row_base(ctx, l)

    def tables(self, ctx: Any) -> tuple[Any, Any]:
        """`(key page table, main page table)` refs (SMEM windows with `hbm_tables`)."""
        if self.hbm_tables:
            return ctx.scr["qi_ckw"], ctx.scr["qi_mtw"]
        return (ctx.extra[CKTAB] if self.carrier else None), ctx.extra[MTAB]

    def _table_copies(self, ctx: Any, l: Any) -> list[Any]:  # noqa: E741
        """Async copies staging layer `l`'s table rows into SMEM windows
        (`hbm_tables`)."""
        # HBM tables are [layers, requests, cols]: a layer is one whole leading-dim
        # block (a row offset `o * requests` into a 2-D table is not tile-aligned for 12
        # requests).
        o = ctx.stream.sp.module_ord(l, self.name) if self.n_layers else 0
        scr = ctx.scr
        return [
            pltpu.make_async_copy(ctx.extra[src].at[o], scr[dst], scr["qi_tsem"].at[i])
            for i, (src, dst) in enumerate(((CKTAB, "qi_ckw"), (MTAB, "qi_mtw")))
        ]

    def prefetch_next(self, ctx: Any, l: Any) -> None:  # noqa: E741
        if not self.hbm_tables:
            return
        for c in self._table_copies(ctx, l):
            c.start()

    def load_tables(self, ctx: Any, l: Any) -> None:  # noqa: E741
        """Copy this layer's table rows into the SMEM windows (`hbm_tables` only)."""
        if not self.hbm_tables:
            return
        cps = self._table_copies(ctx, l)
        if getattr(ctx, "xlayer_prefetch", None) is not None:

            @pl.when(l == 0)
            def _():
                for c in cps:
                    c.start()

        else:
            for c in cps:
                c.start()
        for c in cps:
            c.wait()

    def offset(self, ctx: Any, l: Any) -> Any:  # noqa: E741
        if not self.n_layers:
            return ctx.extra[OFFSET][0]
        return ctx.extra[OFFSET][ctx.stream.sp.module_ord(l, self.name)]

    def extra_inputs(self, g: Any, ex: ExecSpec) -> list[ExtraInput]:
        nreq = ex.MB // ex.T
        return [
            ExtraInput(POOL, "hbm"),
            *(
                [
                    ExtraInput(CK, "hbm"),
                    ExtraInput(
                        CKTAB,
                        "hbm" if self.hbm_tables else "smem",
                        self.table_shape(ex, self.max_groups // GPK // (self.mp or 1)),
                        I32,
                    ),
                ]
                if self.carrier
                else [ExtraInput(CK, "hbm", (nreq, self.max_groups, ix.IDX_DIM), BF16)]
            ),
            ExtraInput(NVIS, "smem", (ex.MB,), I32),
            ExtraInput(TAIL, "smem", (ex.MB,), I32),
            ExtraInput(
                MTAB,
                "hbm" if self.hbm_tables else "smem",
                self.table_shape(ex, self.pps),
                I32,
            ),
            ExtraInput(OFFSET, "smem", (max(1, self.n_layers),), I32),
            ExtraInput(SCALES, "smem", (2,), F32),
            ExtraInput(ROPE, "hbm", (ex.MB, 128), F32),
        ]

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
        G, S, K, MB = self.max_groups, self.max_groups // 128, self.budget, ex.MB
        return super().scratch(g, ex, plan) + [
            *(
                [
                    ScratchReq(
                        "qi_ring",
                        pltpu.VMEM(
                            (
                                2,
                                self.chunk_pages,
                                16,
                                4 if self.carrier == "fp8" else 2,
                                self.ck_lanes,
                            ),
                            jnp.float8_e4m3fn if self.carrier == "fp8" else BF16,
                        ),
                        packed=self.carrier == "fp8",
                    ),
                    ScratchReq("qi_ring_sem", pltpu.SemaphoreType.DMA((2,))),
                ]
                if self.carrier
                else [ScratchReq("qi_ck", pltpu.VMEM((G, ix.IDX_DIM), BF16))]
            ),
            ScratchReq(
                "qi_q", pltpu.VMEM((MB // ex.T, ex.T * ix.IDX_HEADS, ix.IDX_DIM), F32)
            ),
            *(
                [ScratchReq("qi_cc", pltpu.SMEM((1,), I32))]
                if self.bounded_chunks
                else []
            ),
            ScratchReq(
                "qi_s",
                pltpu.VMEM(
                    (
                        ex.T if self.per_request_scores else MB,
                        self.n_chunks,
                        S // self.n_chunks,
                        128,
                    ),
                    F32,
                ),
            ),
            *(
                [
                    ScratchReq(
                        "qi_ckw",
                        pltpu.SMEM((MB // ex.T, G // GPK // (self.mp or 1)), I32),
                    ),
                    ScratchReq("qi_mtw", pltpu.SMEM((MB // ex.T, self.pps), I32)),
                    ScratchReq("qi_tsem", pltpu.SemaphoreType.DMA((2,))),
                ]
                if self.hbm_tables
                else []
            ),
            ScratchReq("qi_th", pltpu.VMEM((MB, 1, 128), I32)),
            ScratchReq("qi_tm", pltpu.VMEM((MB, 1, 128), I32)),
            ScratchReq("qi_nv", pltpu.VMEM((MB, 1, 128), I32)),
            ScratchReq("qi_id", pltpu.VMEM((MB, 1, K), I32)),
            ScratchReq("qi_ids", pltpu.SMEM((MB, K + 128), I32)),
            ScratchReq("qi_kvl", pltpu.SMEM((MB,), I32)),
            ScratchReq("qi_z", pltpu.VMEM((1, 128), I32)),
            *(
                [ScratchReq("qi_dbg", pltpu.VMEM((MB, 4 * ix.IDX_DIM), F32))]
                if self.debug
                else []
            ),
            ScratchReq("qi_sem", pltpu.SemaphoreType.DMA((3,))),
            *(
                [
                    ScratchReq("qx_ssem", pltpu.SemaphoreType.DMA((2,))),
                    ScratchReq("qx_rsem", pltpu.SemaphoreType.DMA((2,))),
                    ScratchReq("qx_credit", pltpu.SemaphoreType.REGULAR((1,))),
                ]
                if self.compressed_dcp
                else []
            ),
        ]

    # ------------------------------------------------------------ in kernel
    def _score_request(
        self,
        ctx: Any,
        q: int,
        qr: jax.Array,
        base: Any = 0,
        last: bool = True,
        row0: Any = None,
        first: bool | None = None,
        c_off: Any = 0,
    ) -> None:
        """Scores of request `q`'s `T` rows into `qi_s[q*T : (q+1)*T]` (chunk-major).

        Carrier mode streams chunks through a 2-slot ring whose slot follows a chunk
        counter
        across requests (`q * n_chunks + c`): request q's last chunk prefetches request
        q+1's
        first chunk (unless `last`), so no request starts its key stream cold; request
        0's
        first chunk is issued here. `first` (default `q == 0`) marks the first request
        of the
        rank's run when the indexer is sharded by request (`shard_index`).
        `compressed_dcp`:
        only this rank's own groups (`qsa_cktab` lists its pages), scored into chunks
        from
        `c_off` on."""
        scr, T = ctx.scr, ctx.ex.T
        r0 = q * T if row0 is None else row0
        rows = slice(r0, r0 + T)
        if not self.carrier:
            cp = pltpu.make_async_copy(
                ctx.extra[CK].at[q], scr["qi_ck"], scr["qi_sem"].at[0]
            )
            cp.start()
            cp.wait()
            st = ix.score_rows(qr, scr["qi_ck"][...])  # [T, G]
            scr["qi_s"][rows, 0] = st.reshape(T, self.max_groups // 128, 128)
            return
        CH, NC, W, MP = self.chunk_pages, self.n_chunks, self.ck_lanes, self.mp
        CG = CH * GPK
        ring, sems = scr["qi_ring"], scr["qi_ring_sem"]
        lanes = pl.ds(0, W)

        def copies(c: Any, s: Any, qq: int = q) -> list[Any]:
            tab, qb = self.tables(ctx)[0], base + qq
            if MP:  # one DMA per manager page of MP contiguous kernel pages
                return [
                    pltpu.make_async_copy(
                        ctx.extra[CK].at[
                            pl.ds(tab[qb, c * (CH // MP) + m] * MP, MP), :, :, lanes
                        ],
                        ring.at[s, pl.ds(m * MP, MP)],
                        sems.at[s],
                    )
                    for m in range(CH // MP)
                ]
            return [
                pltpu.make_async_copy(
                    ctx.extra[CK].at[tab[qb, c * CH + p], :, :, lanes],
                    ring.at[s, p],
                    sems.at[s],
                )
                for p in range(CH)
            ]

        first = (q == 0) if first is None else first

        def issue_first() -> None:
            for cp in copies(0, 0):
                cp.start()
            if self.bounded_chunks:
                scr["qi_cc"][0] = 0

        if isinstance(first, bool):
            if first:
                issue_first()
        else:  # traced (`loop_requests`)
            pl.when(first)(issue_first)
        if self.bounded_chunks:
            # Chunks this request's rows can see (the last row sees the most); slots
            # follow a
            # chunk counter carried across requests, as the fixed count's `q * NC + c`
            # does.
            nv = ctx.extra[NVIS][q * T + T - 1]
            if self.compressed_dcp:
                nv = self._cdcp_local_nv(ctx, nv, jax.lax.rem(ctx.me, self.dcp))
            n_q = jnp.clip(
                (nv + CG - 1) // CG, 1, NC // (self.dcp if self.compressed_dcp else 1)
            )
            c0 = scr["qi_cc"][0]
        else:
            n_q, c0 = NC, q * NC

        def chunk(c: Any, carry: Any) -> Any:
            s = jax.lax.rem(c0 + c, 2)

            @pl.when(c + 1 < n_q)
            def _():
                for cp in copies(c + 1, 1 - s):
                    cp.start()

            if (
                last is not True
            ):  # the next request's first chunk into the slot this chunk frees

                @pl.when((c + 1 == n_q) & jnp.logical_not(last))
                def _():
                    for cp in copies(0, 1 - s, q + 1):
                        cp.start()

            # One wait for the whole slot (the page copies add up to its bytes).
            pltpu.make_async_copy(ring.at[s], ring.at[s], sems.at[s]).wait()
            # Stock BF16KeyReader read: ref bitcast FP8 -> BF16 when carrier == "fp8".
            keys = ring.at[s].bitcast(BF16)[...] if self.carrier == "fp8" else ring[s]
            keys = keys.reshape(CG, W)[:, : ix.IDX_DIM]
            st = ix.score_rows(qr, keys)  # [T, CG]
            scr["qi_s"][rows, c_off + c] = st.reshape(T, CG // 128, 128)
            return carry

        jax.lax.fori_loop(0, n_q, chunk, 0)
        if self.bounded_chunks:
            scr["qi_cc"][0] = c0 + n_q

    def _select(self, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        MB, T, K, G = ex.MB, ex.T, self.budget, self.max_groups
        S, rot = G // 128, self.rot
        with ctx.stream.segment(lazy=False):
            yi = rnd(ctx.stream.dmatmul(IDX_W, scr["xb"], IDX_N))
        cos = scr["qf_rope"][:, : rot // 2]
        sin = scr["qf_rope"][:, rot // 2 : rot]
        iq = ix.index_query(
            yi, ctx.sm(slot, "qsa_iqn"), cos, sin, rot, g.eps, pltpu.bitcast
        )
        nreq = MB // T
        for q in range(
            nreq
        ):  # row-major (row, head) query tile per request, static stores
            for t in range(T):
                for h in range(ix.IDX_HEADS):
                    i = t * ix.IDX_HEADS + h
                    scr["qi_q"][q, i : i + 1, :] = iq[h][q * T + t : q * T + t + 1]
        self.load_tables(ctx, l)
        base = self.tab_base(ctx, l)
        for q in range(nreq):
            self._score_request(
                ctx, q, scr["qi_q"][q].astype(BF16), base, last=q == nreq - 1
            )
        rid = jax.lax.broadcasted_iota(I32, (MB, 1, 1), 0)
        nv = jnp.zeros((MB, 1, 1), I32)
        for r in range(MB):
            nv = jnp.where(rid == r, ctx.extra[NVIS][r], nv)
        ids = jax.lax.broadcasted_iota(
            I32, (MB, S, 128), 1
        ) * 128 + jax.lax.broadcasted_iota(I32, (MB, S, 128), 2)
        bits = jnp.where(
            ids < nv, pltpu.bitcast(scr["qi_s"][...].reshape(MB, S, 128), I32), -1
        )
        thr, tmax = ix.thresholds(
            bits, ids, nv, K, G, fast=self.fast_thr, **self.thr_kw
        )
        scr["qi_th"][...] = jnp.broadcast_to(thr, (MB, 1, 128))
        scr["qi_tm"][...] = jnp.broadcast_to(tmax, (MB, 1, 128))
        scr["qi_nv"][...] = jnp.broadcast_to(nv, (MB, 1, 128))
        consts = ix.compact_consts(S, K)
        lid = consts[-1]
        scr["qi_z"][...] = jnp.zeros((1, 128), I32)

        def row(r: Any, carry: Any) -> Any:
            nvr = scr["qi_nv"][r][:, :1]
            b = jnp.where(
                lid < nvr, pltpu.bitcast(scr["qi_s"][r].reshape(S, 128), I32), -1
            )
            scr["qi_id"][r] = ix.compact_row(
                b, scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1], nvr, K, consts
            )
            # Columns past K are read by the last tile's copies: keep them at group 0.
            cs = [
                pltpu.make_async_copy(
                    scr["qi_id"].at[r],
                    scr["qi_ids"].at[pl.ds(r, 1), pl.ds(0, K)],
                    scr["qi_sem"].at[1],
                ),
                pltpu.make_async_copy(
                    scr["qi_z"],
                    scr["qi_ids"].at[pl.ds(r, 1), pl.ds(K, 128)],
                    scr["qi_sem"].at[2],
                ),
            ]
            for c in cs:
                c.start()
            for c in cs:
                c.wait()
            n, tail = ctx.extra[NVIS][r], ctx.extra[TAIL][r]
            cnt = jnp.minimum(n, K)

            @pl.when(tail > 0)
            def _():
                scr["qi_ids"][r, cnt] = n  # the partial group follows the selection

            scr["qi_kvl"][r] = 4 * cnt + tail
            return carry

        jax.lax.fori_loop(0, MB, row, 0)
        if self.debug:
            for h in range(ix.IDX_HEADS):
                scr["qi_dbg"][:, h * ix.IDX_DIM : (h + 1) * ix.IDX_DIM] = iq[h]
            o = ctx.stream.sp.module_ord(l, self.name)
            for src, dst in ((scr["qi_dbg"], DBG_IQ), (scr["qi_id"], DBG_IDS)):
                c = pltpu.make_async_copy(
                    src, ctx.O[dst].at[o, pl.ds(0, MB)], scr["qi_sem"].at[0]
                )
                c.start()
                c.wait()

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        nh = self.nh(g, ex)
        kv = self._project(ctx, l, slot)
        self._select(ctx, l, slot)
        rows = jax.lax.broadcasted_iota(I32, (ex.MB, 1), 0)

        def row(r: Any, carry: Any) -> Any:
            *outs, g0, pre = carry
            out, g0, pre = attend_row(
                r,
                g0,
                pre,
                nrows=ex.MB,
                pool=ctx.extra[POOL],
                ring=scr["qf_ring"],
                sems=scr["qf_ring_sem"],
                pages=scr["qi_ids"],
                kv_len=scr["qi_kvl"],
                table=self.tables(ctx)[1],
                rows_per_req=ex.T,
                table_row_base=self.tab_base(ctx, l),
                q=scr["qf_q"][r],
                gate=scr["qf_g"][r],
                off=self.offset(ctx, l),
                scale_k=ctx.extra[SCALES][0],
                scale_v=ctx.extra[SCALES][1],
                sm_scale=g.HD**-0.5,
                interpret=ex.interpret,
            )
            return (
                *(jnp.where(rows == r, out[h : h + 1], o) for h, o in enumerate(outs)),
                g0,
                pre,
            )

        zeros = tuple(jnp.zeros((ex.MB, g.HD), F32) for _ in range(nh))
        *outs, _, _ = jax.lax.fori_loop(
            0, ex.MB, row, (*zeros, jnp.int32(0), jnp.int32(0))
        )
        for h, o in enumerate(outs):
            scr["xb2"][:, pl.ds(h * g.HD, g.HD)] = o.astype(BF16)
        kv.wait()
        with ctx.stream.segment(lazy=False):
            return ctx.stream.dmatmul("o_proj", scr["xb2"], g.H)
