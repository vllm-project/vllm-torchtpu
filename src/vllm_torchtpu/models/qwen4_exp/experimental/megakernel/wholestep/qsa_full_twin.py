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
"""q38 HXIDX: the whole step's in-kernel selection split over a twin core pair.

Option `twin_split` (`VLLM_TPU_MK_IDX_TWIN=1`, default off) on the L1-IDX DCP-4 group
block. At 16 rows the whole step has 4 request slots and 8 cores, so with the sharded
indexer (one owner per slot) half the cores own nothing. With `twin_split` a slot is
owned by a twin pair (cores `2p`, `2p + 1`):

1. both twins score the whole request (`_score_request`, unchanged);
2. each twin thresholds and selects HALF of the request's T verify rows (even core the
   first T / 2 rows). Every row has its own threshold, so no merge is needed;
3. one twin exchange (`me ^ 1`) swaps the code rows of the partner's parity and the
   partner rows' `qi_kvl`, `qc_sga`, `qi_th`, `qi_tm`, `qi_nv`;
4. each twin compacts the DCP union halves of its parity (even core halves 0, 2) from
   its code rows OR the partner's (QSPLIT 1 rows);
5. the all-rank exchange sends each half only to the same-parity cores, into the slot
   of the request's pair (`q // npr`, the slot every reader uses).

Bitwise by construction: row-independent selection, integer OR of the code bits and
the unchanged compaction. Above R / 2 request slots the option is inert.
"""

from __future__ import annotations

import logging
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32
from vllm_torchtpu.megakernel.core.ops import round_bf16 as rnd
from vllm_torchtpu.megakernel.core.spec import ScratchReq

from . import indexer as ix
from . import union_attn as ua
from .qsa_full import POOL
from .qsa_full_b import IDX_N, IDX_W, NVIS
from .qsa_full_c import CTXQ, IR_NEW, KR_NEW
from .qsa_full_idx import (
    QSAFullStepGroupIdxBlock,
    _QxEarlyMixin,
    _union_pass_rows,
    _union_prologue,
    compact_union_rows,
)
from .qsa_full_l47f import (
    SINK_IDS,
    SINK_KEY,
    _L47SinkMixin,
    _sink_ids_pass,
    _sink_ids_prologue,
)

TWIN_KEY = "twin_split"
TWIN_CHUNK_KEY = "twin_chunk_score"
TWIN_OCT_KEY = "oct_score"
TWIN_KEYS = (TWIN_KEY, TWIN_CHUNK_KEY, TWIN_OCT_KEY)
TWIN_RANKS = 8  # the served TP: 4 twin pairs, one request slot each at 16 rows
TWIN_SELECT_TRACES: dict = {}  # (MB, R, T) -> traced twin selections (tests)
_LOGGED: set = set()
_log = logging.getLogger("vllm." + __name__)


class QSAFullStepGroupTwinBlock(QSAFullStepGroupIdxBlock):
    """The L1-IDX DCP-4 group block with the twin-pair selection split (`twin_split`;
    inert above R / 2 request slots)."""

    def __init__(
        self,
        *,
        twin_split: int = 0,
        twin_chunk_score: bool = False,
        oct_score: bool = False,
        **kw: Any,
    ) -> None:
        super().__init__(**kw)
        self.twin_split = int(twin_split)
        self.twin_chunk_score = bool(twin_chunk_score)
        self.oct_score = bool(oct_score)
        if self.twin_split:
            assert (
                self.dcp == 4
                and self.shard_index
                and self.loop_requests
                and self.union_lean
            ), (
                "twin_split: main-KV DCP 4, sharded indexer, request loop, union_lean",
                self.dcp,
                self.shard_index,
                self.loop_requests,
                self.union_lean,
            )
            assert self.union_qsplit == 1 and not self.compressed_dcp, (
                "twin_split: QSPLIT 1, no compressed-key DCP",
                self.union_qsplit,
            )

    def _twin_on(self, ex: ExecSpec) -> bool:
        """The pair split runs at most at R / 2 request slots, even R and T."""
        return (
            bool(self.twin_split)
            and ex.R == TWIN_RANKS
            and ex.T % 2 == 0
            and ex.MB // ex.T <= ex.R // 2
        )

    def _quad_on(self, ex: ExecSpec) -> bool:
        """4-core quad split (`small_batch`, `B <= 8`, `T == 4`, `dcp == 4`)."""
        return (
            self.small_batch
            and self._twin_on(ex)
            and ex.T == 4
            and self.dcp == 4
            and ex.NS <= ex.R // 4
            and (self.max_groups // 128) % 4 == 0
        )

    def _quad_chunk_score_on(self, ex: ExecSpec) -> bool:
        """4-way chunk-sharded key scoring across the 4 cores of an active quad."""
        S = self.max_groups // 128
        return (
            self._quad_on(ex)
            and bool(self.carrier)
            and self.n_chunks >= 4
            and self.n_chunks % 4 == 0
            and (S // 4) % 8 == 0
            and (S // self.n_chunks) % 8 == 0
        )

    def _oct_chunk_score_on(self, ex: ExecSpec) -> bool:
        """8-way chunk-sharded key scoring across all 8 TP cores (NS == 1, B == 4)."""
        S = self.max_groups // 128
        return (
            self.oct_score
            and self._quad_chunk_score_on(ex)
            and ex.NS == 1
            and self.n_chunks >= 8
            and self.n_chunks % 8 == 0
            and (S // 8) % 8 == 0
        )

    def _oct_dual_chunk_score_on(self, ex: ExecSpec) -> bool:
        """8-core mirror-octet work-stealing key scoring across quads (NS == 2)."""
        S = self.max_groups // 128
        return (
            self.oct_score
            and self._quad_chunk_score_on(ex)
            and ex.NS == 2
            and self.n_chunks >= 8
            and self.n_chunks % 8 == 0
            and (S // 8) % 8 == 0
        )

    def _twin_chunk_score_on(self, ex: ExecSpec) -> bool:
        """2-way chunk-sharded key scoring across the 2 cores of an active twin pair."""
        S = self.max_groups // 128
        return (
            self.twin_chunk_score
            and self._twin_on(ex)
            and not self._quad_on(ex)
            and ex.T == 4
            and bool(self.carrier)
            and self.n_chunks >= 2
            and self.n_chunks % 2 == 0
            and (S // 2) % 8 == 0
            and (S // self.n_chunks) % 8 == 0
        )

    def _runs(self, ex: ExecSpec) -> int:
        if self._quad_on(ex):
            return ex.R // 4
        return ex.R // 2 if self._twin_on(ex) else super()._runs(ex)

    def _run(self, ctx: Any) -> Any:
        if self._quad_on(ctx.ex):
            return ctx.me // 4
        return ctx.me // 2 if self._twin_on(ctx.ex) else super()._run(ctx)

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
        out = super().scratch(g, ex, plan)
        if not self._twin_on(ex):
            return out
        S = self.max_groups // 128
        if self._quad_on(ex):
            reqs = [
                ScratchReq("qqd_csend", pltpu.VMEM((3, S // 4, 128), I32)),
                ScratchReq("qqd_crecv", pltpu.VMEM((3, S // 4, 128), I32)),
                ScratchReq("qqd_tsend", pltpu.VMEM((3, 8, 128), I32)),
                ScratchReq("qqd_trecv", pltpu.VMEM((3, 8, 128), I32)),
                ScratchReq("qqd_ssem", pltpu.SemaphoreType.DMA((6,))),
                ScratchReq("qqd_rsem", pltpu.SemaphoreType.DMA((6,))),
            ]
            if self._oct_chunk_score_on(ex):
                if self._shard_lean:
                    npr = self._shard_rows(ex)[0]
                    W = 2 * self._union_width(ex) + 128
                    out = [
                        ScratchReq("qgl_recv", pltpu.VMEM((1, npr, 1, W), I32))
                        if s.name == "qgl_recv"
                        else s
                        for s in out
                        if s.name not in ("qgl_send", "qgl_ssem", "qgl_rsem")
                    ]
                reqs += [
                    ScratchReq("qqd_ssend", pltpu.VMEM((3, S // 8, 128), F32)),
                    ScratchReq("qqd_srecv", pltpu.VMEM((3, S // 8, 128), F32)),
                    ScratchReq("qqd_ss_sem", pltpu.SemaphoreType.DMA((3,))),
                    ScratchReq("qqd_sr_sem", pltpu.SemaphoreType.DMA((3,))),
                    ScratchReq("qqd_hsend", pltpu.VMEM((S // 2, 128), F32)),
                    ScratchReq("qqd_hrecv", pltpu.VMEM((S // 2, 128), F32)),
                    ScratchReq("qqd_hs_sem", pltpu.SemaphoreType.DMA((1,))),
                    ScratchReq("qqd_hr_sem", pltpu.SemaphoreType.DMA((1,))),
                ]
            elif self._oct_dual_chunk_score_on(ex):
                reqs += [
                    ScratchReq("qqd_ssend", pltpu.VMEM((3, S // 4, 128), F32)),
                    ScratchReq("qqd_srecv", pltpu.VMEM((3, S // 4, 128), F32)),
                    ScratchReq("qqd_ss_sem", pltpu.SemaphoreType.DMA((3,))),
                    ScratchReq("qqd_sr_sem", pltpu.SemaphoreType.DMA((3,))),
                    ScratchReq("qqd_hsend", pltpu.VMEM((S // 2, 128), F32)),
                    ScratchReq("qqd_hrecv", pltpu.VMEM((S // 2, 128), F32)),
                    ScratchReq("qqd_hs_sem", pltpu.SemaphoreType.DMA((1,))),
                    ScratchReq("qqd_hr_sem", pltpu.SemaphoreType.DMA((1,))),
                ]
            elif self._quad_chunk_score_on(ex):
                reqs += [
                    ScratchReq("qqd_ssend", pltpu.VMEM((3, S // 4, 128), F32)),
                    ScratchReq("qqd_srecv", pltpu.VMEM((3, S // 4, 128), F32)),
                    ScratchReq("qqd_ss_sem", pltpu.SemaphoreType.DMA((3,))),
                    ScratchReq("qqd_sr_sem", pltpu.SemaphoreType.DMA((3,))),
                ]
            return out + reqs
        reqs = [
            ScratchReq("qtw_send", pltpu.VMEM((S // 2, 128), I32)),
            ScratchReq("qtw_recv", pltpu.VMEM((S // 2, 128), I32)),
            ScratchReq("qtw_tsend", pltpu.VMEM((8, 128), I32)),
            ScratchReq("qtw_trecv", pltpu.VMEM((8, 128), I32)),
            ScratchReq("qtw_ssem", pltpu.SemaphoreType.DMA((2,))),
            ScratchReq("qtw_rsem", pltpu.SemaphoreType.DMA((2,))),
        ]
        if self._twin_chunk_score_on(ex):
            reqs += [
                ScratchReq("qtw_ssend", pltpu.VMEM((2, S // 2, 128), F32)),
                ScratchReq("qtw_srecv", pltpu.VMEM((2, S // 2, 128), F32)),
                ScratchReq("qtw_ss_sem", pltpu.SemaphoreType.DMA((1,))),
                ScratchReq("qtw_sr_sem", pltpu.SemaphoreType.DMA((1,))),
            ]
        return out + reqs

    def _score_request_twin(
        self, ctx: Any, q: Any, qr: jax.Array, base: Any = 0
    ) -> None:
        """2-way chunk-sharded `_score_request` across `par = me % 2`, transposing
        each core's owned verify rows (`0:2` vs `2:4`) into `scr['qi_s'][0:2]`."""
        from .qsa_full_b import CK, GPK

        scr, me, T = ctx.scr, ctx.me, ctx.ex.T
        par = jax.lax.rem(me, 2)
        CH, NC, W, MP = self.chunk_pages, self.n_chunks, self.ck_lanes, self.mp
        NCh = NC // 2
        CG = CH * GPK
        S = self.max_groups // 128
        S_c = S // NC
        ring, sems = scr["qi_ring"], scr["qi_ring_sem"]
        lanes = pl.ds(0, W)

        def copies(c: Any, s: Any) -> list[Any]:
            tab, qb = self.tables(ctx)[0], base + q
            if MP:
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

        if self.bounded_chunks:
            nv = ctx.extra[NVIS][q * T + T - 1]
            if self.oct_score:
                n_q = jnp.where(nv > 0, jnp.clip((nv + CG - 1) // CG, 1, NC), 0)
            else:
                n_q = jnp.clip((nv + CG - 1) // CG, 1, NC)
        else:
            n_q = NC
        n_k = jnp.maximum(0, (n_q - par + 1) // 2)

        @pl.when(n_k > 0)
        def _():
            for cp in copies(par, 0):
                cp.start()

        def chunk_k(k: Any, carry: Any) -> Any:
            c = k * 2 + par
            s = jax.lax.rem(k, 2)

            @pl.when(k + 1 < n_k)
            def _():
                for cp in copies(c + 2, 1 - s):
                    cp.start()

            pltpu.make_async_copy(ring.at[s], ring.at[s], sems.at[s]).wait()
            keys = ring.at[s].bitcast(BF16)[...] if self.carrier == "fp8" else ring[s]
            keys = keys.reshape(CG, W)[:, : ix.IDX_DIM]
            st = ix.score_rows(qr, keys)
            scr["qi_s"][0:T, k] = st.reshape(T, S_c, 128)
            return carry

        jax.lax.fori_loop(0, n_k, chunk_k, 0)

        def _do_twsx():
            with ctx.stream.sc("qsa_twsx", 2):

                @pl.when(par == 0)
                def _():
                    scr["qtw_ssend"][...] = scr["qi_s"][2:4, pl.ds(0, NCh)].reshape(
                        2, S // 2, 128
                    )

                @pl.when(par == 1)
                def _():
                    scr["qtw_ssend"][...] = scr["qi_s"][0:2, pl.ds(0, NCh)].reshape(
                        2, S // 2, 128
                    )

                ctx.comm.exchange(
                    [
                        pltpu.make_async_remote_copy(
                            src_ref=scr["qtw_ssend"],
                            dst_ref=scr["qtw_srecv"],
                            send_sem=scr["qtw_ss_sem"].at[0],
                            recv_sem=scr["qtw_sr_sem"].at[0],
                            device_id=(me ^ 1,),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    ]
                )

                @pl.when(par == 0)
                def _():
                    own_s = scr["qi_s"][0:2, pl.ds(0, NCh)]
                    peer_s = scr["qtw_srecv"][...].reshape(2, NCh, S_c, 128)
                    scr["qi_s"][0:2] = jnp.stack((own_s, peer_s), axis=2).reshape(
                        2, NC, S_c, 128
                    )

                @pl.when(par == 1)
                def _():
                    own_s = scr["qi_s"][2:4, pl.ds(0, NCh)]
                    peer_s = scr["qtw_srecv"][...].reshape(2, NCh, S_c, 128)
                    scr["qi_s"][0:2] = jnp.stack((peer_s, own_s), axis=2).reshape(
                        2, NC, S_c, 128
                    )

        if self.oct_score and self.bounded_chunks:
            pl.when(n_q > 0)(_do_twsx)
        else:
            _do_twsx()

    def _score_request_quad(
        self, ctx: Any, q: Any, qr: jax.Array, base: Any = 0
    ) -> None:
        """4-way chunk-sharded `_score_request` across `cid = me % 4`, transposing
        each core's owned verify row `t = cid` into `scr['qi_s'][0]`."""
        from .qsa_full_b import CK, GPK

        scr, me, T = ctx.scr, ctx.me, ctx.ex.T
        cid = jax.lax.rem(me, 4)
        CH, NC, W, MP = self.chunk_pages, self.n_chunks, self.ck_lanes, self.mp
        NCh = NC // 4
        CG = CH * GPK
        S = self.max_groups // 128
        S_c = S // NC
        ring, sems = scr["qi_ring"], scr["qi_ring_sem"]
        lanes = pl.ds(0, W)

        def copies(c: Any, s: Any) -> list[Any]:
            tab, qb = self.tables(ctx)[0], base + q
            if MP:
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

        if self.bounded_chunks:
            nv = ctx.extra[NVIS][q * T + T - 1]
            n_q = jnp.clip((nv + CG - 1) // CG, 1, NC)
        else:
            n_q = NC
        n_k = jnp.maximum(0, (n_q - cid + 3) // 4)

        @pl.when(n_k > 0)
        def _():
            for cp in copies(cid, 0):
                cp.start()

        def chunk_k(k: Any, carry: Any) -> Any:
            c = k * 4 + cid
            s = jax.lax.rem(k, 2)

            @pl.when(k + 1 < n_k)
            def _():
                for cp in copies(c + 4, 1 - s):
                    cp.start()

            pltpu.make_async_copy(ring.at[s], ring.at[s], sems.at[s]).wait()
            keys = ring.at[s].bitcast(BF16)[...] if self.carrier == "fp8" else ring[s]
            keys = keys.reshape(CG, W)[:, : ix.IDX_DIM]
            st = ix.score_rows(qr, keys)
            scr["qi_s"][0:T, k] = st.reshape(T, S_c, 128)
            return carry

        jax.lax.fori_loop(0, n_k, chunk_k, 0)
        with ctx.stream.sc("qsa_qdsx", 2):
            for c_me in range(4):

                @pl.when(cid == c_me)
                def _(c_me=c_me):
                    for off in (1, 2, 3):
                        p = c_me ^ off
                        scr["qqd_ssend"][off - 1] = scr["qi_s"][
                            p, pl.ds(0, NCh)
                        ].reshape(S // 4, 128)

            descs = [
                pltpu.make_async_remote_copy(
                    src_ref=scr["qqd_ssend"].at[off - 1],
                    dst_ref=scr["qqd_srecv"].at[off - 1],
                    send_sem=scr["qqd_ss_sem"].at[off - 1],
                    recv_sem=scr["qqd_sr_sem"].at[off - 1],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in (1, 2, 3)
            ]
            ctx.comm.exchange(descs)
            for c_me in range(4):

                @pl.when(cid == c_me)
                def _(c_me=c_me):
                    own_s = scr["qi_s"][c_me, pl.ds(0, NCh)]
                    parts = [
                        own_s
                        if rem == c_me
                        else scr["qqd_srecv"][(c_me ^ rem) - 1].reshape(NCh, S_c, 128)
                        for rem in range(4)
                    ]
                    scr["qi_s"][0] = jnp.stack(parts, axis=1).reshape(NC, S_c, 128)

    def _score_request_oct(
        self, ctx: Any, q: Any, qr: jax.Array, base: Any = 0
    ) -> None:
        """8-way chunk-sharded `_score_request` across all 8 TP cores (`me in 0..7`),
        giving both quads (`0..3` and `4..7`) row `cid = me % 4`'s full scores at
        `scr['qi_s'][0]` with 2x smaller per-core key DMA & MXU work."""
        from .qsa_full_b import CK, GPK

        scr, me, T = ctx.scr, ctx.me, ctx.ex.T
        cid = jax.lax.rem(me, 4)
        CH, NC, W, MP = self.chunk_pages, self.n_chunks, self.ck_lanes, self.mp
        NCh8 = NC // 8
        CG = CH * GPK
        S = self.max_groups // 128
        S_c = S // NC
        ring, sems = scr["qi_ring"], scr["qi_ring_sem"]
        lanes = pl.ds(0, W)

        def copies(c: Any, s: Any) -> list[Any]:
            tab, qb = self.tables(ctx)[0], base + q
            if MP:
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

        if self.bounded_chunks:
            nv = ctx.extra[NVIS][q * T + T - 1]
            n_q = jnp.where(nv > 0, jnp.clip((nv + CG - 1) // CG, 1, NC), 0)
        else:
            n_q = NC
        n_k = jnp.maximum(0, (n_q - me + 7) // 8)

        @pl.when(n_k > 0)
        def _():
            for cp in copies(me, 0):
                cp.start()

        def chunk_k(k: Any, carry: Any) -> Any:
            c = k * 8 + me
            s = jax.lax.rem(k, 2)

            @pl.when(k + 1 < n_k)
            def _():
                for cp in copies(c + 8, 1 - s):
                    cp.start()

            pltpu.make_async_copy(ring.at[s], ring.at[s], sems.at[s]).wait()
            keys = ring.at[s].bitcast(BF16)[...] if self.carrier == "fp8" else ring[s]
            keys = keys.reshape(CG, W)[:, : ix.IDX_DIM]
            st = ix.score_rows(qr, keys)
            scr["qi_s"][0:T, k] = st.reshape(T, S_c, 128)
            return carry

        jax.lax.fori_loop(0, n_k, chunk_k, 0)

        def _do_ocsx():
            with ctx.stream.sc("qsa_ocsx", 2):
                for c_me in range(4):

                    @pl.when(cid == c_me)
                    def _(c_me=c_me):
                        for off in (1, 2, 3):
                            p = c_me ^ off
                            scr["qqd_ssend"][off - 1] = scr["qi_s"][
                                p, pl.ds(0, NCh8)
                            ].reshape(S // 8, 128)

                descs = [
                    pltpu.make_async_remote_copy(
                        src_ref=scr["qqd_ssend"].at[off - 1],
                        dst_ref=scr["qqd_srecv"].at[off - 1],
                        send_sem=scr["qqd_ss_sem"].at[off - 1],
                        recv_sem=scr["qqd_sr_sem"].at[off - 1],
                        device_id=(me ^ off,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for off in (1, 2, 3)
                ]
                ctx.comm.exchange(descs)
                for c_me in range(4):

                    @pl.when(cid == c_me)
                    def _(c_me=c_me):
                        own_s = scr["qi_s"][c_me, pl.ds(0, NCh8)]
                        parts = [
                            own_s
                            if rem == c_me
                            else scr["qqd_srecv"][(c_me ^ rem) - 1].reshape(
                                NCh8, S_c, 128
                            )
                            for rem in range(4)
                        ]
                        scr["qqd_hsend"][...] = jnp.stack(parts, axis=1).reshape(
                            S // 2, 128
                        )

                ctx.comm.exchange(
                    [
                        pltpu.make_async_remote_copy(
                            src_ref=scr["qqd_hsend"],
                            dst_ref=scr["qqd_hrecv"],
                            send_sem=scr["qqd_hs_sem"].at[0],
                            recv_sem=scr["qqd_hr_sem"].at[0],
                            device_id=(me ^ 4,),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    ]
                )
                own_half = scr["qqd_hsend"][...].reshape(NCh8, 4, S_c, 128)
                peer_half = scr["qqd_hrecv"][...].reshape(NCh8, 4, S_c, 128)

                @pl.when(me < 4)
                def _():
                    scr["qi_s"][0] = jnp.stack((own_half, peer_half), axis=1).reshape(
                        NC, S_c, 128
                    )

                @pl.when(me >= 4)
                def _():
                    scr["qi_s"][0] = jnp.stack((peer_half, own_half), axis=1).reshape(
                        NC, S_c, 128
                    )

        if self.bounded_chunks:
            pl.when(n_q > 0)(_do_ocsx)
        else:
            _do_ocsx()

    def _score_requests_oct_dual(
        self,
        ctx: Any,
        qr0: jax.Array,
        qr1: jax.Array,
        base: Any = 0,
    ) -> None:
        """8-core mirror-octet work-stealing `_score_request` across `q in (0, 1)` for
        `NS == 2` (`B == 8`): `q = 0` uses `idx0 = me` and `q = 1` uses `idx1 = 7 - me`
        over one pipelined double-buffered DMA ring, assembling `q = 0` on Quad 0
        (`me < 4`) and `q = 1` on Quad 1 (`me >= 4`) at `scr['qi_s'][0]`."""
        from .qsa_full_b import CK, GPK

        scr, me, T = ctx.scr, ctx.me, ctx.ex.T
        cid = jax.lax.rem(me, 4)
        idx0 = me
        idx1 = 7 - me
        CH, NC, W, MP = self.chunk_pages, self.n_chunks, self.ck_lanes, self.mp
        NCh8 = NC // 8
        NCh4 = NC // 4
        CG = CH * GPK
        S = self.max_groups // 128
        S_c = S // NC
        ring, sems = scr["qi_ring"], scr["qi_ring_sem"]
        lanes = pl.ds(0, W)

        def copies_for(q_val: Any, c_val: Any, s_val: Any) -> list[Any]:
            tab, qb = self.tables(ctx)[0], base + q_val
            if MP:
                return [
                    pltpu.make_async_copy(
                        ctx.extra[CK].at[
                            pl.ds(tab[qb, c_val * (CH // MP) + m] * MP, MP), :, :, lanes
                        ],
                        ring.at[s_val, pl.ds(m * MP, MP)],
                        sems.at[s_val],
                    )
                    for m in range(CH // MP)
                ]
            return [
                pltpu.make_async_copy(
                    ctx.extra[CK].at[tab[qb, c_val * CH + p], :, :, lanes],
                    ring.at[s_val, p],
                    sems.at[s_val],
                )
                for p in range(CH)
            ]

        if self.bounded_chunks:
            nv0 = ctx.extra[NVIS][T - 1]
            nv1 = ctx.extra[NVIS][2 * T - 1]
            n_q0 = jnp.where(nv0 > 0, jnp.clip((nv0 + CG - 1) // CG, 1, NC), 0)
            n_q1 = jnp.where(nv1 > 0, jnp.clip((nv1 + CG - 1) // CG, 1, NC), 0)
        else:
            n_q0 = jnp.int32(NC)
            n_q1 = jnp.int32(NC)
        n_k0 = jnp.maximum(0, (n_q0 - idx0 + 7) // 8)
        n_k1 = jnp.maximum(0, (n_q1 - idx1 + 7) // 8)
        n_tot = n_k0 + n_k1

        @pl.when(n_tot > 0)
        def _():
            q_init = jnp.where(n_k0 > 0, 0, 1)
            c_init = jnp.where(n_k0 > 0, idx0, idx1)
            for cp in copies_for(q_init, c_init, 0):
                cp.start()

        def step_body(step: Any, carry: Any) -> Any:
            s = jax.lax.rem(step, 2)
            nxt = step + 1

            @pl.when(nxt < n_tot)
            def _():
                nxt_q1 = nxt >= n_k0
                nq = jnp.where(nxt_q1, 1, 0)
                nk = jnp.where(nxt_q1, nxt - n_k0, nxt)
                nc = jnp.where(nxt_q1, nk * 8 + idx1, nk * 8 + idx0)
                for cp in copies_for(nq, nc, 1 - s):
                    cp.start()

            pltpu.make_async_copy(ring.at[s], ring.at[s], sems.at[s]).wait()
            keys = ring.at[s].bitcast(BF16)[...] if self.carrier == "fp8" else ring[s]
            keys = keys.reshape(CG, W)[:, : ix.IDX_DIM]
            is_q1 = step >= n_k0
            qr_s = jnp.where(is_q1, qr1, qr0)
            dst_c = jnp.where(is_q1, NCh8 + (step - n_k0), step)
            st = ix.score_rows(qr_s, keys)
            scr["qi_s"][0:T, dst_c] = st.reshape(T, S_c, 128)
            return carry

        jax.lax.fori_loop(0, n_tot, step_body, 0)
        any_active = (n_q0 > 0) | (n_q1 > 0)
        need_hswap = (n_q0 > 4) | (n_q1 > 4)

        def _do_oc2sx():
            with ctx.stream.sc("qsa_oc2sx", 2):
                for c_me in range(4):

                    @pl.when(cid == c_me)
                    def _(c_me=c_me):
                        for off in (1, 2, 3):
                            p = c_me ^ off
                            scr["qqd_ssend"][off - 1] = scr["qi_s"][
                                p, pl.ds(0, NCh4)
                            ].reshape(S // 4, 128)

                descs = [
                    pltpu.make_async_remote_copy(
                        src_ref=scr["qqd_ssend"].at[off - 1],
                        dst_ref=scr["qqd_srecv"].at[off - 1],
                        send_sem=scr["qqd_ss_sem"].at[off - 1],
                        recv_sem=scr["qqd_sr_sem"].at[off - 1],
                        device_id=(me ^ off,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for off in (1, 2, 3)
                ]
                ctx.comm.exchange(descs)
                for c_me in range(4):

                    @pl.when(cid == c_me)
                    def _(c_me=c_me):
                        own_s = scr["qi_s"][c_me, pl.ds(0, NCh4)]
                        srcs = [
                            own_s
                            if rem == c_me
                            else scr["qqd_srecv"][(c_me ^ rem) - 1].reshape(
                                NCh4, S_c, 128
                            )
                            for rem in range(4)
                        ]
                        q0_half = jnp.stack(
                            [srcs[rem][:NCh8] for rem in range(4)], axis=1
                        )
                        q1_half = jnp.stack(
                            [srcs[3 - rem][NCh8:] for rem in range(4)], axis=1
                        )
                        own_h = jnp.where(me < 4, q0_half, q1_half)
                        send_h = jnp.where(me < 4, q1_half, q0_half)
                        scr["qqd_hrecv"][...] = own_h.reshape(S // 2, 128)
                        scr["qqd_hsend"][...] = send_h.reshape(S // 2, 128)

                own_half = scr["qqd_hrecv"][...].reshape(NCh8, 4, S_c, 128)

                @pl.when(need_hswap)
                def _():
                    ctx.comm.exchange(
                        [
                            pltpu.make_async_remote_copy(
                                src_ref=scr["qqd_hsend"],
                                dst_ref=scr["qqd_hrecv"],
                                send_sem=scr["qqd_hs_sem"].at[0],
                                recv_sem=scr["qqd_hr_sem"].at[0],
                                device_id=(me ^ 4,),
                                device_id_type=pl.DeviceIdType.MESH,
                            )
                        ]
                    )

                peer_half = jnp.where(
                    need_hswap,
                    scr["qqd_hrecv"][...].reshape(NCh8, 4, S_c, 128),
                    jnp.zeros_like(own_half),
                )
                scr["qi_s"][0] = jnp.stack((own_half, peer_half), axis=1).reshape(
                    NC, S_c, 128
                )

        if self.bounded_chunks:
            pl.when(any_active)(_do_oc2sx)
        else:
            _do_oc2sx()

    def _quad_exchange(self, ctx: Any, lo: Any) -> None:
        """Exchange quarter code slices and row scalars across the 4-core quad."""
        scr, me = ctx.scr, ctx.me
        S = self.max_groups // 128
        cid = jax.lax.rem(me, 4)
        lane = jax.lax.broadcasted_iota(I32, (1, 128), 1)
        row = jax.lax.broadcasted_iota(I32, (8, 128), 0)
        ln = jax.lax.broadcasted_iota(I32, (8, 128), 1)
        with ctx.stream.sc("qsa_qdx", 2):
            for c_me in range(4):

                @pl.when(cid == c_me)
                def _(c_me=c_me):
                    for off in (1, 2, 3):
                        p = c_me ^ off
                        scr["qqd_csend"][off - 1] = scr["qu_code"][
                            pl.ds(p, S // 4, stride=4), :
                        ]

            r_own = lo + cid
            vals = (
                scr["qi_kvl"][r_own],
                scr["qc_sga"][r_own],
                jnp.sum(jnp.where(lane == 0, scr["qi_th"][r_own], 0)),
                jnp.sum(jnp.where(lane == 0, scr["qi_tm"][r_own], 0)),
                jnp.sum(jnp.where(lane == 0, scr["qi_nv"][r_own], 0)),
            )
            tile = jnp.zeros((8, 128), I32)
            for k, v in enumerate(vals):
                tile = jnp.where((row == 0) & (ln == k), v, tile)
            for idx in range(3):
                scr["qqd_tsend"][idx] = tile
            descs = [
                pltpu.make_async_remote_copy(
                    src_ref=scr["qqd_csend"].at[off - 1],
                    dst_ref=scr["qqd_crecv"].at[off - 1],
                    send_sem=scr["qqd_ssem"].at[off - 1],
                    recv_sem=scr["qqd_rsem"].at[off - 1],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in (1, 2, 3)
            ] + [
                pltpu.make_async_remote_copy(
                    src_ref=scr["qqd_tsend"].at[off - 1],
                    dst_ref=scr["qqd_trecv"].at[off - 1],
                    send_sem=scr["qqd_ssem"].at[2 + off],
                    recv_sem=scr["qqd_rsem"].at[2 + off],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in (1, 2, 3)
            ]
            ctx.comm.exchange(descs)
            for off in (1, 2, 3):
                r_peer = lo + (cid ^ off)
                got = scr["qqd_trecv"][off - 1]
                gj = [
                    jnp.sum(jnp.where((row == 0) & (ln == k), got, 0)) for k in range(5)
                ]
                scr["qi_kvl"][r_peer] = gj[0]
                scr["qc_sga"][r_peer] = gj[1]
                scr["qi_th"][r_peer] = jnp.broadcast_to(gj[2], (1, 128))
                scr["qi_tm"][r_peer] = jnp.broadcast_to(gj[3], (1, 128))
                scr["qi_nv"][r_peer] = jnp.broadcast_to(gj[4], (1, 128))

    def _twin_exchange(self, ctx: Any, lo: Any, n: int) -> None:
        """Rows `[lo, lo + n)` (one request): send the partner the code rows of its
        parity and this twin's rows' state; receive the partner's. The received code
        rows stay in `qtw_recv` (OR-ed in by `_qsplit_compact`)."""
        scr, me = ctx.scr, ctx.me
        S = self.max_groups // 128
        h = n // 2
        par = jax.lax.rem(me, 2)
        lane = jax.lax.broadcasted_iota(I32, (1, 128), 1)
        with ctx.stream.sc("qsa_twx", 2):
            for p in (0, 1):  # parity p sends the code rows of parity 1 - p

                @pl.when(par == p)
                def _(p=p):
                    scr["qtw_send"][...] = scr["qu_code"][
                        pl.ds(1 - p, S // 2, stride=2), :
                    ]

            own = lo + par * h
            tile = jnp.zeros((8, 128), I32)
            row = jax.lax.broadcasted_iota(I32, (8, 128), 0)
            ln = jax.lax.broadcasted_iota(I32, (8, 128), 1)
            for j in range(h):
                r = own + j
                vals = (
                    scr["qi_kvl"][r],
                    scr["qc_sga"][r],
                    jnp.sum(jnp.where(lane == 0, scr["qi_th"][r], 0)),
                    jnp.sum(jnp.where(lane == 0, scr["qi_tm"][r], 0)),
                    jnp.sum(jnp.where(lane == 0, scr["qi_nv"][r], 0)),
                )
                for k, v in enumerate(vals):
                    tile = jnp.where((row == j) & (ln == k), v, tile)
            scr["qtw_tsend"][...] = tile
            descs = [
                pltpu.make_async_remote_copy(
                    src_ref=scr[s],
                    dst_ref=scr[d],
                    send_sem=scr["qtw_ssem"].at[i],
                    recv_sem=scr["qtw_rsem"].at[i],
                    device_id=(me ^ 1,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for i, (s, d) in enumerate(
                    (("qtw_send", "qtw_recv"), ("qtw_tsend", "qtw_trecv"))
                )
            ]
            ctx.comm.exchange(descs)
            other = lo + (1 - par) * h
            got = scr["qtw_trecv"][...]
            for j in range(h):
                r = other + j
                gj = [
                    jnp.sum(jnp.where((row == j) & (ln == k), got, 0)) for k in range(5)
                ]
                scr["qi_kvl"][r] = gj[0]
                scr["qc_sga"][r] = gj[1]
                scr["qi_th"][r] = jnp.broadcast_to(gj[2], (1, 128))
                scr["qi_tm"][r] = jnp.broadcast_to(gj[3], (1, 128))
                scr["qi_nv"][r] = jnp.broadcast_to(gj[4], (1, 128))

    def _compact_rows(
        self, ctx: Any, q: Any, r: int, code: jax.Array, KU: int, npr: int, D: int
    ) -> None:
        if not (self._oct_chunk_score_on(ctx.ex) and self._shard_lean):
            return super()._compact_rows(ctx, q, r, code, KU, npr, D)
        scr = ctx.scr
        consts = ua.union_consts(code.shape[0], KU)

        def put(j0: int, w: int, ids: jax.Array, codes: jax.Array) -> None:
            scr["qgl_recv"][0, 0, :, pl.ds(j0, w)] = ids
            scr["qgl_recv"][0, 0, :, pl.ds(KU + j0, w)] = codes

        if not self.union_bounded:
            ids, codes, nu = compact_union_rows(code, KU, consts, D, r)
            put(0, KU, ids, codes)
            scr["qu_n"][q, r] = jnp.sum(nu)
            return
        pro = _union_prologue(code, consts)
        scr["qu_n"][q, r] = jnp.sum(pro[-1])
        nsc = scr["qu_n"][q, r]
        W = consts[2].shape[0]
        for j0 in range(0, KU, W):

            @pl.when(nsc > j0)
            def _(j0=j0):
                ids, codes = _union_pass_rows(pro, consts, j0, D, r)
                put(j0, W, ids, codes)

    def _qsplit_compact(self, ctx: Any, q: Any, KU: int, npr: int) -> None:
        """The DCP union halves of this twin's parity, from both twins' code rows."""
        if not self._twin_on(ctx.ex):
            return super()._qsplit_compact(ctx, q, KU, npr)
        scr = ctx.scr
        D = max(self.dcp, 1)
        S = self.max_groups // 128
        gpp = ctx.extra[POOL].shape[1] // ua.MICRO
        if self._quad_on(ctx.ex):
            assert gpp == 128 and S % D == 0, (
                "quad_split: QSPLIT rows need 128 groups per pool block",
                gpp,
                S,
                D,
            )
            cid = jax.lax.rem(ctx.me, 4)
            for c_me in range(4):

                @pl.when(cid == c_me)
                def _(c_me=c_me):
                    code = (
                        scr["qu_code"][pl.ds(c_me, S // D, stride=D), :]
                        | scr["qqd_crecv"][0]
                        | scr["qqd_crecv"][1]
                        | scr["qqd_crecv"][2]
                    )
                    self._compact_rows(ctx, q, c_me, code, KU, npr, D)

            return
        assert gpp == 128 and S % (2 * D) == 0, (
            "twin_split: QSPLIT rows need 128 groups per pool block",
            gpp,
            S,
            D,
        )
        par = jax.lax.rem(ctx.me, 2)
        for p in (0, 1):

            @pl.when(par == p)
            def _(p=p):
                # Half r holds rows r, r + D, ...; the partner's bits of those rows
                # sit at `qtw_recv` rows (r - p) / 2 + 2 j.
                for r in range(p, D, 2):
                    code = (
                        scr["qu_code"][pl.ds(r, S // D, stride=D), :]
                        | scr["qtw_recv"][pl.ds((r - p) // 2, S // D, stride=2), :]
                    )
                    self._compact_rows(ctx, q, r, code, KU, npr, D)

    def _exchange_lean(self, ctx: Any) -> None:
        """`_LeanMixin._exchange_lean` with each half sent only to the same-parity
        cores, into the receiver's slot of this pair (`qgl_recv[run]`); both twins
        hold every row's `qi_kvl` / `qc_sga` after the twin exchange."""
        ex = ctx.ex
        if not self._twin_on(ex):
            return super()._exchange_lean(ctx)
        scr, T = ctx.scr, ex.T
        nreq, KU = self._active_nreq(ex), self._union_width(ex)
        npr = self._shard_rows(ex)[0]
        me, D = ctx.me, max(self.dcp, 1)
        lane = jax.lax.broadcasted_iota(I32, (1, 128), 1)
        run = self._run(ctx)
        if self._quad_on(ex):
            cid = jax.lax.rem(me, 4)
            with ctx.stream.sc("qsa_ux", 2):
                scr["qi_z"][...] = jnp.zeros((1, 128), I32)

                @pl.when(run < nreq)
                def _():
                    q = run
                    tail = jnp.zeros((1, 128), I32)
                    tail = jnp.where(lane == cid, scr["qu_n"][q, cid], tail)
                    for t in range(T):
                        tail = jnp.where(lane == D + t, scr["qi_kvl"][q * T + t], tail)
                        tail = jnp.where(
                            lane == D + T + t, scr["qc_sga"][q * T + t], tail
                        )
                    for c_me in range(4):

                        @pl.when(cid == c_me)
                        def _(c_me=c_me):
                            scr["qgl_send"][c_me, 0, :, pl.ds(2 * KU, 128)] = tail
                            scr["qgl_recv"][run] = scr["qgl_send"][c_me]

                for c_me in range(4):

                    @pl.when(cid == c_me)
                    def _(c_me=c_me):
                        desc = pltpu.make_async_remote_copy(
                            src_ref=scr["qgl_send"].at[c_me],
                            dst_ref=scr["qgl_recv"].at[run],
                            send_sem=scr["qgl_ssem"].at[0],
                            recv_sem=scr["qgl_rsem"].at[0],
                            device_id=(me ^ 4,),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                        ctx.comm.exchange([desc])

                for q in range(nreq):
                    tail = scr["qgl_recv"][q, 0, :, pl.ds(2 * KU, 128)]
                    scr["qu_n"][q, cid] = jnp.sum(jnp.where(lane == cid, tail, 0))
                    for t in range(T):
                        scr["qi_kvl"][q * T + t] = jnp.sum(
                            jnp.where(lane == D + t, tail, 0)
                        )
                        scr["qc_sga"][q * T + t] = jnp.sum(
                            jnp.where(lane == D + T + t, tail, 0)
                        )
            return
        with ctx.stream.sc("qsa_ux", 2):
            scr["qi_z"][...] = jnp.zeros((1, 128), I32)

            def pack(i: Any, carry: Any) -> Any:
                q = jnp.minimum(run * npr + i, nreq - 1)
                tail = jnp.zeros((1, 128), I32)
                for r in range(D):
                    tail = jnp.where(lane == r, scr["qu_n"][q, r], tail)
                for t in range(T):
                    tail = jnp.where(lane == D + t, scr["qi_kvl"][q * T + t], tail)
                    tail = jnp.where(lane == D + T + t, scr["qc_sga"][q * T + t], tail)
                for hh in range(D):
                    scr["qgl_send"][hh, i, :, pl.ds(2 * KU, 128)] = tail
                return carry

            jax.lax.fori_loop(0, npr, pack, 0)
            scr["qgl_recv"][run] = scr["qgl_send"][jax.lax.rem(me, D)]
            descs = [
                pltpu.make_async_remote_copy(
                    src_ref=scr["qgl_send"].at[jax.lax.rem(me ^ off, D)],
                    dst_ref=scr["qgl_recv"].at[run],
                    send_sem=scr["qgl_ssem"].at[k],
                    recv_sem=scr["qgl_rsem"].at[k],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for k, off in enumerate(range(2, ex.R, 2))
            ]
            ctx.comm.exchange(descs)

            def unpack(q: Any, carry: Any) -> Any:
                o = q // npr
                tail = scr["qgl_recv"][o, q - o * npr, :, pl.ds(2 * KU, 128)]
                for r in range(D):
                    scr["qu_n"][q, r] = jnp.sum(jnp.where(lane == r, tail, 0))
                for t in range(T):
                    scr["qi_kvl"][q * T + t] = jnp.sum(
                        jnp.where(lane == D + t, tail, 0)
                    )
                    scr["qc_sga"][q * T + t] = jnp.sum(
                        jnp.where(lane == D + T + t, tail, 0)
                    )
                return carry

            jax.lax.fori_loop(0, nreq, unpack, 0)

    def _select(self, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        if not self._twin_on(ctx.ex):
            return super()._select(ctx, l, slot)
        key = (ctx.ex.MB, ctx.ex.R, ctx.ex.T)
        TWIN_SELECT_TRACES[key] = TWIN_SELECT_TRACES.get(key, 0) + 1
        return self._twin_select(ctx, l, slot)

    def _twin_select(self, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        """`qsa_full_idx._IdxMixin._select` (generated copy) with the twin split:
        `select_rows` thresholds and selects this twin's half of the request's rows,
        then the twin exchange, then the union halves of this twin's parity."""
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        MB, T, K, G = ex.MB, ex.T, self.budget, self.max_groups
        S, rot = G // 128, self.rot
        ctx._slot = slot
        lean, batch, recent = self.union_lean, self._bg, self._br
        with ctx.stream.sc("qsa_idx_proj", 2), ctx.stream.segment(lazy=False):
            yi = rnd(ctx.stream.dmatmul(IDX_W, scr["xb"], IDX_N))
        cos = scr["qf_rope"][:, : rot // 2]
        sin = scr["qf_rope"][:, rot // 2 : rot]
        iq = ix.index_query(
            yi, ctx.sm(slot, "qsa_iqn"), cos, sin, rot, g.eps, pltpu.bitcast
        )
        raw = yi[:, 4 * ix.IDX_DIM : 5 * ix.IDX_DIM]
        scr["qc_ir"][...] = raw.astype(BF16)
        o = ctx.stream.sp.module_ord(l, self.name)
        outs = [
            pltpu.make_async_copy(
                scr[src], ctx.O[dst].at[o, pl.ds(0, MB)], scr["qc_osem"].at[i]
            )
            for i, (src, dst) in enumerate((("qf_kr", KR_NEW), ("qc_ir", IR_NEW)))
        ]
        for c in outs:
            c.start()
        nreq = self._active_nreq(ex)
        for q in range(nreq):
            for t in range(T):
                for h in range(ix.IDX_HEADS):
                    i = t * ix.IDX_HEADS + h
                    scr["qi_q"][q, i : i + 1, :] = iq[h][q * T + t : q * T + t + 1]
        NC = self.n_chunks
        gid = (
            jax.lax.broadcasted_iota(I32, (T, NC, S // NC, 128), 1) * (G // NC)
            + jax.lax.broadcasted_iota(I32, (T, NC, S // NC, 128), 2) * 128
            + jax.lax.broadcasted_iota(I32, (T, NC, S // NC, 128), 3)
        )
        npr = self._shard_rows(ex)[0] if self.shard_index else nreq
        quad_on = self._quad_on(ex)
        oct_chunk = self._oct_chunk_score_on(ex)
        oct_dual_chunk = self._oct_dual_chunk_score_on(ex)
        quad_chunk = self._quad_chunk_score_on(ex)
        twin_chunk = self._twin_chunk_score_on(ex)

        def select_rows(lo: Any, n: int, s0: Any) -> None:
            """Thresholds, row selection and the request's union (rows `[lo, lo + n)`,
            scores at `qi_s[s0 …]`)."""
            if quad_on:
                tw = jax.lax.rem(ctx.me, 4)
                lo_r, n_r = lo + tw, 1
                s0_r = s0 if quad_chunk else s0 + tw
            else:
                tw = jax.lax.rem(ctx.me, 2) * (n // 2)  # this twin's half of the rows
                lo_r, n_r = lo + tw, n // 2
                s0_r = s0 if twin_chunk else s0 + tw
            rid = jax.lax.broadcasted_iota(I32, (n_r, 1, 1), 0) + lo_r
            nv = jnp.zeros((n_r, 1, 1), I32)
            for i in range(n_r):  # `lo_r` is traced
                nv = jnp.where(rid == lo_r + i, ctx.extra[NVIS][lo_r + i], nv)
            ids = jax.lax.broadcasted_iota(
                I32, (n_r, S, 128), 1
            ) * 128 + jax.lax.broadcasted_iota(I32, (n_r, S, 128), 2)
            sc = pltpu.bitcast(scr["qi_s"][pl.ds(s0_r, n_r)].reshape(n_r, S, 128), I32)
            bits = jnp.where(ids < nv, sc, -1)
            with ctx.stream.sc("qsa_thr", 2):
                thr, tmax = self._idx_thresholds(
                    bits, ids, nv, K, G
                )  # q38 L1-IDX S2P radix-2
            scr["qi_th"][pl.ds(lo_r, n_r)] = jnp.broadcast_to(thr, (n_r, 1, 128))
            scr["qi_tm"][pl.ds(lo_r, n_r)] = jnp.broadcast_to(tmax, (n_r, 1, 128))
            scr["qi_nv"][pl.ds(lo_r, n_r)] = jnp.broadcast_to(nv, (n_r, 1, 128))
            consts = ix.compact_consts(S, K)
            lid = consts[-1]
            scr["qi_z"][...] = jnp.zeros((1, 128), I32)
            if self.select_opt and lean:
                with ctx.stream.sc("qsa_rowsel", 2):
                    code_acc = jnp.zeros((S, 128), I32)
                    for i in range(n_r):
                        r = lo_r + i
                        nvr = scr["qi_nv"][r][:, :1]
                        ga = ctx.extra[CTXQ][r // T] // 4
                        b = jnp.where(
                            lid < nvr,
                            pltpu.bitcast(scr["qi_s"][s0_r + i].reshape(S, 128), I32),
                            -1,
                        )
                        th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                        ov = nvr > K
                        sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (
                            ~ov & (b >= 0)
                        )
                        scr["qc_sga"][r] = jnp.sum((sel & (lid == ga)).astype(I32))
                        pool_sel = sel & (lid < ga)
                        kept = jnp.sum(pool_sel.astype(I32))
                        code_acc = code_acc | jnp.where(
                            pool_sel, jnp.left_shift(1, tw + i), 0
                        )
                        scr["qi_kvl"][r] = 4 * kept
                    scr["qu_code"][...] = code_acc
            else:
                scr["qu_code"][...] = jnp.zeros((S, 128), I32)

                def row(r: Any, carry: Any) -> Any:
                    nvr = scr["qi_nv"][r][:, :1]
                    ga = ctx.extra[CTXQ][r // T] // 4
                    b = jnp.where(
                        lid < nvr,
                        pltpu.bitcast(
                            scr["qi_s"][s0_r + (r - lo_r)].reshape(S, 128),
                            I32,
                        ),
                        -1,
                    )
                    th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                    ov = nvr > K
                    sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (
                        ~ov & (b >= 0)
                    )
                    # Recent groups (>= g_a) leave the pool path; remember whether g_a
                    # was selected.
                    scr["qc_sga"][r] = jnp.sum((sel & (lid == ga)).astype(I32))
                    kept = jnp.sum((sel & (lid < ga)).astype(I32))
                    # Row bit r - lo of every pool-path group it selects.
                    scr["qu_code"][...] = scr["qu_code"][...] | jnp.where(
                        sel & (lid < ga), jnp.left_shift(1, r - lo), 0
                    )
                    if (
                        not lean and self._need_ids()
                        # MM: the row's compacted ids (read only by the per-row path and
                        # the debug output)
                    ):
                        bp = jnp.where(lid < ga, b, -1)
                        b2 = jnp.where(sel & (lid < ga), bp, -1)
                        pos = ix.compact_row(
                            b2,
                            jnp.zeros((1, 1), I32),
                            jnp.zeros((1, 1), I32) + G,
                            jnp.zeros((1, 1), I32) + kept,
                            K,
                            consts,
                        )
                        scr["qi_id"][r] = pos
                        if not self._skip_qi_ids():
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
                    scr["qi_kvl"][r] = 4 * kept
                    return carry

                with ctx.stream.sc("qsa_rowsel", 2):
                    jax.lax.fori_loop(lo_r, lo_r + n_r, row, 0)
            if quad_on:
                self._quad_exchange(ctx, lo)
            else:
                self._twin_exchange(ctx, lo, n)
            KU, D = self._union_width(ex), max(self.dcp, 1)
            with ctx.stream.sc("qsa_ucompact", 2):
                if (
                    self.union_qsplit and D > 1
                ):  # q38 L1-IDX QSPLIT: each DCP rank's own rows of the code array
                    self._qsplit_compact(ctx, lo // T, KU, npr)
                else:
                    # Main-KV DCP: one union per DCP rank over the groups it owns (group
                    # g lives on rank
                    # (g // groups-per-page) % D), each compacted ascending.
                    code_all = scr["qu_code"][...]
                    gpp = ctx.extra[POOL].shape[1] // ua.MICRO
                    gidx = jax.lax.broadcasted_iota(
                        I32, (S, 128), 0
                    ) * 128 + jax.lax.broadcasted_iota(I32, (S, 128), 1)
                    for r in range(D):
                        code = (
                            code_all
                            if D == 1
                            else jnp.where(
                                jax.lax.rem(gidx // gpp, D) == r, code_all, 0
                            )
                        )
                        self._compact(ctx, lo // T, r, code, KU, npr)

        self.load_tables(ctx, l)
        if self.loop_requests:
            for q in range(nreq):  # static stores into the request-major copies
                scr["qc_irq"][q] = raw[q * T : (q + 1) * T]
                scr["qc_kvq"][q] = scr["qf_kv"][q * T : (q + 1) * T].astype(F32)
        if recent:
            self._recent_issue(ctx, l)
        if batch:
            self._new_groups(ctx, l, raw)

        def group(q: Any, raw_q: Any) -> tuple[Any, Any]:
            """(fresh key, group id) of request `q`'s completed group."""
            if batch:
                return scr["qb_ck"][q], self._gc(ctx, q)
            return self._new_group(ctx, l, q, raw_q)

        def score_merge(
            q: Any, qr: Any, ck: Any, gc: Any, first: Any, last: Any
        ) -> None:
            if oct_chunk:
                self._score_request_oct(ctx, q, qr, self.tab_base(ctx, l))
                s_new = ix.score_rows(
                    qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
                )
                cid = jax.lax.rem(ctx.me, 4)
                s_row = jnp.where(
                    cid == 0,
                    s_new[0, 0],
                    jnp.where(
                        cid == 1,
                        s_new[1, 0],
                        jnp.where(cid == 2, s_new[2, 0], s_new[3, 0]),
                    ),
                )
                scr["qi_s"][0] = jnp.where(gid[0] == gc, s_row, scr["qi_s"][0])
                select_rows(q * T, T, 0)
                return
            if quad_chunk:
                self._score_request_quad(ctx, q, qr, self.tab_base(ctx, l))
                s_new = ix.score_rows(
                    qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
                )
                cid = jax.lax.rem(ctx.me, 4)
                s_row = jnp.where(
                    cid == 0,
                    s_new[0, 0],
                    jnp.where(
                        cid == 1,
                        s_new[1, 0],
                        jnp.where(cid == 2, s_new[2, 0], s_new[3, 0]),
                    ),
                )
                scr["qi_s"][0] = jnp.where(gid[0] == gc, s_row, scr["qi_s"][0])
                select_rows(q * T, T, 0)
                return
            if twin_chunk:
                self._score_request_twin(ctx, q, qr, self.tab_base(ctx, l))
                s_new = ix.score_rows(
                    qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
                )
                par = jax.lax.rem(ctx.me, 2)
                s_own = jnp.where(par == 0, s_new[0:2, :1], s_new[2:4, :1]).reshape(
                    2, 1, 1, 1
                )
                scr["qi_s"][0:2] = jnp.where(gid[0:2] == gc, s_own, scr["qi_s"][0:2])
                select_rows(q * T, T, 0)
                return
            self._score_request(
                ctx,
                q,
                qr,
                self.tab_base(ctx, l),
                row0=0,
                first=first,
                last=last,
                c_off=0,
            )
            s_new = ix.score_rows(
                qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
            )
            scr["qi_s"][0:T] = jnp.where(
                gid == gc, s_new[:, :1].reshape(T, 1, 1, 1), scr["qi_s"][0:T]
            )
            select_rows(q * T, T, 0)

        exchange = self._exchange_lean if lean else self._exchange_selection
        if oct_chunk:
            raw_0 = (
                (scr["qc_irq"][0] if not batch else None)
                if self.loop_requests
                else raw[0:T]
            )
            ck, gc = group(0, raw_0)
            score_merge(0, scr["qi_q"][0].astype(BF16), ck, gc, True, True)
            if recent:
                self._recent_finish(ctx, l)
            else:
                self._recent_tile(ctx, l, 0)
            if self.shard_index and not self._shard_lean:
                exchange(ctx)
        elif oct_dual_chunk:
            raw_0 = (
                (scr["qc_irq"][0] if not batch else None)
                if self.loop_requests
                else raw[0:T]
            )
            raw_1 = (
                (scr["qc_irq"][1] if not batch else None)
                if self.loop_requests
                else raw[T : 2 * T]
            )
            ck0, gc0 = group(0, raw_0)
            ck1, gc1 = group(1, raw_1)
            qr0 = scr["qi_q"][0].astype(BF16)
            qr1 = scr["qi_q"][1].astype(BF16)
            self._score_requests_oct_dual(ctx, qr0, qr1, self.tab_base(ctx, l))
            q_own = self._run(ctx)
            qr_own = jnp.where(ctx.me < 4, qr0, qr1)
            ck_own = jnp.where(ctx.me < 4, ck0, ck1)
            gc_own = jnp.where(ctx.me < 4, gc0, gc1)
            s_new = ix.score_rows(
                qr_own, jnp.broadcast_to(ck_own.astype(BF16), (8, ix.IDX_DIM))
            )
            cid = jax.lax.rem(ctx.me, 4)
            s_row = jnp.where(
                cid == 0,
                s_new[0, 0],
                jnp.where(
                    cid == 1,
                    s_new[1, 0],
                    jnp.where(cid == 2, s_new[2, 0], s_new[3, 0]),
                ),
            )
            scr["qi_s"][0] = jnp.where(gid[0] == gc_own, s_row, scr["qi_s"][0])
            select_rows(q_own * T, T, 0)
            if recent:
                self._recent_finish(ctx, l)
            else:
                self._recent_tile(ctx, l, 0)
                self._recent_tile(ctx, l, 1)
            if self.shard_index:
                exchange(ctx)
        elif self.loop_requests:

            def req(q: Any, carry: Any) -> Any:
                ck, gc = group(q, scr["qc_irq"][q] if not batch else None)

                def own() -> None:
                    score_merge(
                        q,
                        scr["qi_q"][q].astype(BF16),
                        ck,
                        gc,
                        jax.lax.rem(q, npr) == 0,
                        (jax.lax.rem(q, npr) == npr - 1) | (q == nreq - 1),
                    )

                if self.shard_index:
                    pl.when(q // npr == self._run(ctx))(own)
                else:
                    own()
                if not recent:
                    self._recent_tile(ctx, l, q)
                return carry

            jax.lax.fori_loop(
                0, nreq, req, 0
            ) if not self.select_owned else self._owned_slots(
                ctx, nreq, npr, group, score_merge
            )  # q38 L1-SELLOOP
            if recent:
                self._recent_finish(ctx, l)
            if self.shard_index:
                exchange(ctx)
        elif self.shard_index:
            for q in range(nreq):
                ck, gc = group(q, raw[q * T : (q + 1) * T])

                @pl.when(q // npr == self._run(ctx))
                def _(q=q, ck=ck, gc=gc):
                    score_merge(
                        q,
                        scr["qi_q"][q].astype(BF16),
                        ck,
                        gc,
                        q % npr == 0,
                        q % npr == npr - 1 or q == nreq - 1,
                    )

                if not recent:
                    self._recent_tile(ctx, l, q)
            if recent:
                self._recent_finish(ctx, l)
            exchange(ctx)
        else:
            for q in range(nreq):
                qr = scr["qi_q"][q].astype(BF16)
                self._score_request(
                    ctx, q, qr, self.tab_base(ctx, l), last=q == nreq - 1, row0=0
                )
                ck, gc = group(q, raw[q * T : (q + 1) * T])
                s_new = ix.score_rows(
                    qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
                )[:, :1]
                # The completed group's fresh key replaces its stale cached column.
                scr["qi_s"][0:T] = jnp.where(
                    gid == gc, s_new.reshape(T, 1, 1, 1), scr["qi_s"][0:T]
                )
                if not recent:
                    self._recent_tile(ctx, l, q)
                select_rows(q * T, T, 0)
            if recent:
                self._recent_finish(ctx, l)
        for c in outs:
            c.wait()
        if batch:
            for c in self._new_group_outs(ctx, l):
                c.wait()
        if self.debug:  # the kernel's queries (and, without B2, the pool-path ids)
            from .qsa_full_b import DBG_IDS, DBG_IQ

            for h in range(ix.IDX_HEADS):
                scr["qi_dbg"][:, h * ix.IDX_DIM : (h + 1) * ix.IDX_DIM] = iq[h]
            pairs = ((scr["qi_dbg"], DBG_IQ),) + (
                () if lean else ((scr["qi_id"], DBG_IDS),)
            )
            for src, dst in pairs:
                c = pltpu.make_async_copy(
                    src, ctx.O[dst].at[o, pl.ds(0, MB)], scr["qi_sem"].at[0]
                )
                c.start()
                c.wait()


class _TwinSinkMixin:
    """Layer-47 sink export under ``twin_split``: each twin exports its own T / 2 rows
    of the pair's request at local rows ``[i * T // 2, (i + 1) * T // 2)``, so the
    host's rank-major all-gather lays the rows out in request order."""

    def sink_rows(self: Any, ex: ExecSpec) -> int:
        if not self._twin_on(ex):
            return super().sink_rows(ex)  # type: ignore[misc]
        if self._quad_on(ex):
            return self._shard_rows(ex)[0]
        return self._shard_rows(ex)[0] * ex.T // 2

    def _sink_export(self: Any, ctx: Any, q: Any, npr: int) -> None:
        if not self._twin_on(ctx.ex):
            return super()._sink_export(ctx, q, npr)  # type: ignore[misc]
        from .qsa_full_lean import _union_pass, _union_prologue

        ex, scr = ctx.ex, ctx.scr
        T, K, S = ex.T, self.budget, self.max_groups // 128
        W = min(K, ua.UNION_CHUNK)
        assert K % W == 0, (K, W)
        consts = ua.union_consts(S, K)
        lid = jax.lax.broadcasted_iota(I32, (S, 128), 0) * 128 + (
            jax.lax.broadcasted_iota(I32, (S, 128), 1)
        )
        i = q - self._run(ctx) * npr
        if self._quad_on(ex):
            cid = jax.lax.rem(ctx.me, 4)
            s_idx = 0 if self._quad_chunk_score_on(ex) else cid
            if self._oct_chunk_score_on(ex):
                i = 0
                export_cond = ctx._l47_last & (ctx.me < 4)
            else:
                export_cond = ctx._l47_last

            @pl.when(export_cond)
            def _():
                r = q * T + cid
                nvr = scr["qi_nv"][r][:, :1]
                b = jnp.where(
                    lid < nvr,
                    pltpu.bitcast(scr["qi_s"][s_idx].reshape(S, 128), I32),
                    -1,
                )
                th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                ov = nvr > K
                sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (~ov & (b >= 0))
                if getattr(self, "select_opt", False):
                    pro = _sink_ids_prologue(sel, consts)
                    for j0 in range(0, K, W):
                        scr["qs_row"][0, :, pl.ds(j0, W)] = _sink_ids_pass(
                            pro, consts, j0
                        )
                else:
                    pro = _union_prologue(sel.astype(I32), consts)
                    for j0 in range(0, K, W):
                        ids, _ = _union_pass(pro, consts, j0)
                        scr["qs_row"][0, :, pl.ds(j0, W)] = ids
                c = pltpu.make_async_copy(
                    scr["qs_row"],
                    ctx.O[SINK_IDS].at[pl.ds(i, 1)],
                    scr["qs_sem"].at[0],
                )
                c.start()
                c.wait()

            return
        h = T // 2
        par = jax.lax.rem(ctx.me, 2)
        twin_chunk = self._twin_chunk_score_on(ex)
        if getattr(self, "select_opt", False):

            @pl.when(ctx._l47_last)
            def _():
                prev_c = None
                for j in range(h):
                    t = par * h + j
                    s_idx = j if twin_chunk else t
                    r = q * T + t
                    nvr = scr["qi_nv"][r][:, :1]
                    b = jnp.where(
                        lid < nvr,
                        pltpu.bitcast(scr["qi_s"][s_idx].reshape(S, 128), I32),
                        -1,
                    )
                    th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                    ov = nvr > K
                    sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (
                        ~ov & (b >= 0)
                    )
                    pro = _sink_ids_prologue(sel, consts)
                    chunks = [
                        (j0, _sink_ids_pass(pro, consts, j0)) for j0 in range(0, K, W)
                    ]
                    if prev_c is not None:
                        prev_c.wait()
                    for j0, ids in chunks:
                        scr["qs_row"][0, :, pl.ds(j0, W)] = ids
                    prev_c = pltpu.make_async_copy(
                        scr["qs_row"],
                        ctx.O[SINK_IDS].at[pl.ds(i * h + j, 1)],
                        scr["qs_sem"].at[0],
                    )
                    prev_c.start()
                if prev_c is not None:
                    prev_c.wait()

            return

        @pl.when(ctx._l47_last)
        def _():
            for j in range(h):
                t = par * h + j
                s_idx = j if twin_chunk else t
                r = q * T + t
                nvr = scr["qi_nv"][r][:, :1]
                b = jnp.where(
                    lid < nvr,
                    pltpu.bitcast(scr["qi_s"][s_idx].reshape(S, 128), I32),
                    -1,
                )
                th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                ov = nvr > K
                sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (~ov & (b >= 0))
                pro = _union_prologue(sel.astype(I32), consts)
                for j0 in range(0, K, W):
                    ids, _ = _union_pass(pro, consts, j0)
                    scr["qs_row"][0, :, pl.ds(j0, W)] = ids
                c = pltpu.make_async_copy(
                    scr["qs_row"],
                    ctx.O[SINK_IDS].at[pl.ds(i * h + j, 1)],
                    scr["qs_sem"].at[0],
                )
                c.start()
                c.wait()


class QSAFullStepGroupTwinQxBlock(_QxEarlyMixin, QSAFullStepGroupTwinBlock):
    """... with X-DCP-QX-EARLY."""


class QSAFullStepGroupL47FTwinBlock(
    _TwinSinkMixin, _L47SinkMixin, QSAFullStepGroupTwinBlock
):
    """... with the layer-47 sink export."""


class QSAFullStepGroupL47FTwinQxBlock(
    _TwinSinkMixin, _L47SinkMixin, QSAFullStepGroupTwinQxBlock
):
    """... with X-DCP-QX-EARLY and the layer-47 sink export."""


TWIN_CLASSES: dict[tuple[bool, bool], type] = {
    (False, False): QSAFullStepGroupTwinBlock,
    (True, False): QSAFullStepGroupTwinQxBlock,
    (False, True): QSAFullStepGroupL47FTwinBlock,
    (True, True): QSAFullStepGroupL47FTwinQxBlock,
}


def twin_step_block(indexed: dict, qsa: dict | None) -> Any:
    """None unless ``twin_split`` is in the indexed options; else the twin class for
    ``(qx_early, l47_sink)``, with ``select_owned`` taken out and engaged on the block.
    Refuses every configuration it is not built for."""
    if not indexed.get(TWIN_KEY):
        return None
    dcp = int(indexed.get("dcp", 1) or 1)
    if dcp <= 1:
        rec_fb = ("fallback_dcp", dcp)
        if rec_fb not in _LOGGED:
            _LOGGED.add(rec_fb)
            _log.info(
                "q38 HXIDX VLLM_TPU_MK_IDX_TWIN=1 inactive at main-KV DCP %d "
                "(needs DCP 4); falling back to lean whole-step QSA block",
                dcp,
            )
        return None
    owned = int(indexed.get("select_owned", 0) or 0)
    sink = bool(indexed.get(SINK_KEY))
    rest = {
        k: v
        for k, v in indexed.items()
        if k not in (TWIN_KEY, "select_owned", SINK_KEY)
    }
    problems = []
    if int(rest.get("dcp", 1) or 1) != 4:
        problems.append("main-KV DCP 4")
    if not owned:
        problems.append("VLLM_TPU_MK_SELECT_OWNED")
    for k, what in (
        ("shard_index", "wholeshard"),
        ("loop_requests", "wholeloop"),
        ("union_attn", "wholeunion"),
        ("union_lean", "VLLM_TPU_MK_UNION_LEAN"),
        ("union_bounded", "VLLM_TPU_MK_UNION_BOUNDED"),
        ("slot_batch", "VLLM_TPU_MK_SLOT_BATCH"),
    ):
        if not rest.get(k):
            problems.append(what)
    if int(rest.get("union_qsplit", 0) or 0) != 1:
        problems.append("VLLM_TPU_MK_UNION_QSPLIT=1")
    if rest.get("compressed_dcp"):
        problems.append("no compressed-key DCP")
    if problems:
        raise ValueError(
            "q38 HXIDX VLLM_TPU_MK_IDX_TWIN=1 needs: " + ", ".join(problems)
        )
    qx = "qx_early" in rest
    cls = TWIN_CLASSES[(qx, sink)]
    kw = dict(rest, **(qsa or {}), twin_split=1)
    if sink:
        kw["l47_sink"] = True
    blk = cls(**kw)
    blk.engage_select_owned(owned)
    rec = (cls.__name__, qx, sink, owned)
    if rec not in _LOGGED:
        _LOGGED.add(rec)
        _log.info(
            "q38 HXIDX twin selection split: block %s qx_early=%s l47_sink=%s "
            "select_owned=%d (<= R / 2 request slots; inert above)",
            *rec,
        )
    return blk
