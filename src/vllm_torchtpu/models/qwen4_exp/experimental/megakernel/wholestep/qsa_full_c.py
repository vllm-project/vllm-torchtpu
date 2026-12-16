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
"""Stage C: the step's own tokens, with no in-place cache write inside the kernel.

The stock layer writes this step's K/V (FP8), raw ring rows and any completed group's
compressed key BEFORE scoring and attention. In-kernel writes would need the pool
aliased
inside a communicating call (refused by the core, and the pattern behind the
fused-KV-writer
hang), so the kernel instead keeps the step's tokens in VMEM and emits the cache rows as
outputs for a post-kernel scatter:

* compressed key of the group completed this step (`g_c`, one per request when T = 4):
  members = this step's raw index-key rows or the request's raw ring, bf16 mean, gemma
  norm,
  index RoPE at the group's first position; scored in place of the (stale) cached
  column;
* attention: the pool path reads only selected groups below `g_a = ctx // 4` (wholly
  older
  than the step); the <= 2 groups holding the step's tokens form a per-request "recent
  tile"
  of 8 slots (old members from the pool, the step's tokens FP8-quantised like the stock
  write), masked per row: causal, the row's partial group, and `g_a` only if complete
  for
  the row and selected;
* outputs: `qsa_kv_new` (stage A), `qsa_ck_new [requests, 128]`, `qsa_ring_new
  [requests, 8, 128]`.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import (
    MICRO,
    _unpack_kv,
    attend_row,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, rmsnorm
from vllm_torchtpu.megakernel.core.ops import round_bf16 as rnd
from vllm_torchtpu.megakernel.core.spec import (
    ExtraInput,
    ScratchReq,
    SmallField,
    StateDecl,
)

from . import indexer as ix
from . import union_attn as ua
from .qsa_full import POOL, SCALES
from .qsa_full_b import GPK, IDX_N, IDX_W, MTAB, NVIS, TAIL, QSAFullIndexedBlock

CTXQ = "qsa_ctx"  # [requests] tokens before this step
RING = "qsa_ring"  # [requests, 8, 128] raw index-key ring (lane = position % 8)
ROPE_CK = (
    "qsa_rope_ck"  # [requests, 128] RoPE row at the completed group's first position
)
CK_NEW = "qsa_ck_new"
RING_NEW = "qsa_ring_new"
# Projections the post-kernel scatter feeds to the stock cache writers
# (`pooled_qsa.qsa_cache_writes`): the un-normed key and the raw index key per row.
KR_NEW = "qsa_kr_new"
UNION_STATS = (
    "qsa_union_stats"  # [UNION_STATS_REQS, 1, 128] int32 per QSA layer (`union_stats`)
)
# Fixed request capacity of the stats output (64-row buckets / T): its shape must not
# follow the
# bucket, or the torch op's fake output makes vLLM's trace branch on the token count
# (w06g/w07g:
# ShapeSpecializationError 's72 <= 4' at bucket 32).
UNION_STATS_REQS = 16
IR_NEW = "qsa_ir_new"
FP8_MAX = 448.0


def _scoped(name: str, level: int = 2):
    """Run the method under `ctx.stream.sc(name, level)` (VLLM_TPU_MK_SCOPES)."""

    def wrap(fn):
        @functools.wraps(fn)
        def inner(self, ctx, *a, **k):
            with ctx.stream.sc(name, level):
                return fn(self, ctx, *a, **k)

        return inner

    return wrap


def quant_fp8(x: jax.Array, scale: Any) -> jax.Array:
    """Stock cache write: `clip(x / scale, +-448) -> e4m3`, read back as f32 `*
    scale`.
    """
    return pool_units(x, scale) * scale


def pool_units(x: jax.Array, scale: Any) -> jax.Array:
    """The FP8 value the stock write would store (`clip(x / scale) -> e4m3`), as f32:
    the units
    `attend_row` reads pool tiles in (it applies the scales itself)."""
    return jnp.clip(x / scale, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn).astype(F32)


def pick_row(rows: jax.Array, idx: Any) -> jax.Array:
    """`rows[idx]` for a traced `idx` by a masked sum (exact: one nonzero term)."""
    sel = jax.lax.broadcasted_iota(I32, (rows.shape[0], 1), 0) == idx
    return jnp.sum(jnp.where(sel, rows, 0.0), axis=0, keepdims=True)


class QSAFullStepBlock(QSAFullIndexedBlock):
    """Stage B + the step's own tokens (compressed key, recent tile, cache-row
    outputs).
    """

    def _skip_qi_ids(self) -> bool:
        """SMEM `qi_ids` is read only by non-union `attend_row`."""
        return self.skip_rowcompact and self.union_attn

    def _need_ids(self) -> bool:
        """Whether row-level `qi_id` / `compact_row` is consumed anywhere."""
        skip = self.skip_rowcompact and self.union_attn
        return (not skip) or self.debug

    @_scoped("qsa_score")
    def _score_request(self, ctx: Any, *a: Any, **k: Any) -> Any:
        return super()._score_request(ctx, *a, **k)

    def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
        return super().smalls(g, ex) + [SmallField("qsa_ikn", ix.IDX_DIM)]

    def outputs(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        nreq = ex.MB // ex.T
        return (
            super().outputs(g, ex)
            + [
                StateDecl(CK_NEW, (nreq, 1, ix.IDX_DIM), BF16, "w"),
                StateDecl(RING_NEW, (nreq, 8, ix.IDX_DIM), BF16, "w"),
                StateDecl(KR_NEW, (ex.MB, g.HD), BF16, "w"),
                StateDecl(IR_NEW, (ex.MB, ix.IDX_DIM), BF16, "w"),
            ]
            + (
                [StateDecl(UNION_STATS, (UNION_STATS_REQS, 1, 128), I32, "w")]
                if self.union_stats
                else []
            )
        )

    def host_update_states(self, g, ex, pos, states, raw_outputs):  # noqa: ANN001
        out = super().host_update_states(g, ex, pos, states, raw_outputs)
        out.update({k: raw_outputs[k] for k in (CK_NEW, RING_NEW, KR_NEW, IR_NEW)})
        if self.union_stats:
            out[UNION_STATS] = raw_outputs[UNION_STATS]
        return out

    def extra_inputs(self, g: Any, ex: ExecSpec) -> list[ExtraInput]:
        nreq = ex.MB // ex.T
        return super().extra_inputs(g, ex) + [
            ExtraInput(CTXQ, "smem", (nreq,), I32),
            ExtraInput(
                RING, "hbm", (self.meta_rows(ex), 8, ix.IDX_DIM), BF16
            ),  # per layer
            ExtraInput(ROPE_CK, "hbm", (nreq, 1, 128), F32),
        ]

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
        nreq, f8 = ex.MB // ex.T, jnp.float8_e4m3fn
        drop: set[str] = set()
        if self._skip_qi_ids():
            drop.add("qi_ids")
        if not self._need_ids():
            drop.add("qi_id")
        base_scratch = [
            req for req in super().scratch(g, ex, plan) if req.name not in drop
        ]
        return (
            base_scratch
            + [
                ScratchReq("qc_ring", pltpu.VMEM((8, ix.IDX_DIM), BF16)),
                ScratchReq("qc_rope", pltpu.VMEM((1, 128), F32)),
                ScratchReq("qc_ck", pltpu.VMEM((1, ix.IDX_DIM), BF16)),
                ScratchReq("qc_rnew", pltpu.VMEM((8, ix.IDX_DIM), BF16)),
                ScratchReq("qc_old", pltpu.VMEM((MICRO, 1, 4, 256), f8), packed=True),
                ScratchReq("qc_rk", pltpu.VMEM((nreq, 8, 256), F32)),
                ScratchReq("qc_rv", pltpu.VMEM((nreq, 8, 256), F32)),
                ScratchReq("qc_sga", pltpu.SMEM((ex.MB,), I32)),
                ScratchReq(
                    "qc_sem", pltpu.SemaphoreType.DMA((4 if self.async_dma else 3,))
                ),
                ScratchReq("qf_kr", pltpu.VMEM((ex.MB, g.HD), BF16)),
                ScratchReq("qc_ir", pltpu.VMEM((ex.MB, ix.IDX_DIM), BF16)),
                ScratchReq("qc_osem", pltpu.SemaphoreType.DMA((2,))),
            ]
            + (
                [
                    # Request-major copies for the traced request index of
                    # `loop_requests`: a dynamic
                    # `[q * T, (q + 1) * T)` sublane window of a row-major tile is not
                    # provably aligned
                    # (Mosaic E2003); a leading-dim index is.
                    ScratchReq("qc_irq", pltpu.VMEM((nreq, ex.T, ix.IDX_DIM), F32)),
                    ScratchReq("qc_kvq", pltpu.VMEM((nreq, ex.T, 2 * g.HD), F32)),
                ]
                if self.loop_requests
                else []
            )
            + (
                [
                    # `xreq_loads`: the request loop's loads, one bank per request, all
                    # issued before the loop.
                    ScratchReq("qx_ring", pltpu.VMEM((nreq, 8, ix.IDX_DIM), BF16)),
                    ScratchReq("qx_rope", pltpu.VMEM((nreq, 1, 128), F32)),
                    ScratchReq(
                        "qx_old",
                        pltpu.VMEM((nreq, MICRO, 1, 4, 256), f8),
                        packed=True,
                    ),
                    ScratchReq("qx_sem", pltpu.SemaphoreType.DMA((3 * nreq,))),
                ]
                if self.xreq_loads
                else []
            )
            + (self._shard_scratch(ex) if self.shard_index else [])
            + (self._union_scratch(ex) if self.union_attn else [])
            + (self._dcp_scratch(g, ex) if self.dcp > 1 else [])
            + (self._split_scratch(g, ex) if self.union_split else [])
        )

    def _dcp_scratch(self, g: Any, ex: ExecSpec) -> list[ScratchReq]:
        """Main-KV DCP: the pair rank's q (`qd_q`), this rank's partial over its own
        heads
        (`qd_o` / `qd_l`) and the partial over the pair rank's heads sent to it (`qd_os`
        /
        `qd_ls`, received into `qd_or` / `qd_lr`); lse rows lane-broadcast `[nh, 128]`.
        """
        nh = self.nh(g, ex)
        o, lse = pltpu.VMEM((ex.MB, nh, g.HD), F32), pltpu.VMEM((ex.MB, nh, 128), F32)
        return [
            ScratchReq("qd_q", pltpu.VMEM((ex.MB, nh, g.HD), F32)),
            ScratchReq("qd_o", o),
            ScratchReq("qd_l", lse),
            ScratchReq("qd_os", o),
            ScratchReq("qd_ls", lse),
            ScratchReq("qd_or", o),
            ScratchReq("qd_lr", lse),
        ] + [
            ScratchReq(f"qd_{k}sem{i}", pltpu.SemaphoreType.DMA((1,)))
            for i in range(3)
            for k in "sr"
        ]

    def _split_scratch(self, g: Any, ex: ExecSpec) -> list[ScratchReq]:
        """`union_split` over a group of `S` ranks (`me ^ j`, j < S): peer `me ^ j`'s q
        (`qs_q[j - 1]`), this rank's partial over its own heads (`qs_o` / `qs_l`), the
        partial over peer `me ^ j`'s heads sent to it (`qs_os[j - 1]` / `qs_ls[j - 1]`)
        and the one peer `me ^ j` computed for this rank's heads (`qs_or[j - 1]` /
        `qs_lr[j - 1]`). Partials are head-major `[nh, MB, HD]` and a row's lse of head
        `h` sits in lane `h` of `[MB, 128]`: dense tiles to exchange, and the combine
        works on whole `[MB, HD]` heads (`qf_gh`: the gates, head-major). Separate
        from the main-KV DCP scratch (`_dcp_scratch`), which is unchanged."""
        S = self.union_split
        # The group must share one KV head: rank r holds head r // (R / NKV).
        assert (ex.R // g.NKV) % S == 0, (ex.R, g.NKV, S)
        nh, P = self.nh(g, ex), S - 1
        assert nh <= 128, nh
        o, lse = pltpu.VMEM((nh, ex.MB, g.HD), F32), pltpu.VMEM((ex.MB, 128), F32)
        po = pltpu.VMEM((P, nh, ex.MB, g.HD), F32)
        plse = pltpu.VMEM((P, ex.MB, 128), F32)
        return [
            ScratchReq("qs_q", pltpu.VMEM((P, ex.MB, nh, g.HD), F32)),
            ScratchReq("qf_gh", o),
            ScratchReq("qs_o", o),
            ScratchReq("qs_l", lse),
            ScratchReq("qs_os", po),
            ScratchReq("qs_ls", plse),
            ScratchReq("qs_or", po),
            ScratchReq("qs_lr", plse),
        ] + [
            ScratchReq(f"qs_{k}sem{i}", pltpu.SemaphoreType.DMA((P,)))
            for i in range(3)
            for k in "sr"
        ]

    def _split_group(self, ctx: Any, src: Any, dst: Any, i: int) -> list:
        """Copies `src(j)` -> `dst[j - 1]` of group peer `me ^ j` (j = 1 .. S - 1):
        every rank's slot `j - 1` receives from its peer `me ^ j` (XOR is symmetric)."""
        scr, me = ctx.scr, ctx.me
        return [
            pltpu.make_async_remote_copy(
                src_ref=src(j),
                dst_ref=dst.at[j - 1],
                send_sem=scr[f"qs_ssem{i}"].at[j - 1],
                recv_sem=scr[f"qs_rsem{i}"].at[j - 1],
                device_id=(me ^ j,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for j in range(1, self.union_split)
        ]

    def _split_attend(self, ctx: Any, l: Any, zeros: tuple, qx: list) -> None:  # noqa: E741
        """`union_split`: the group's q (`qx`, started after the projection) landed,
        then the union attention over this rank's tiles for every group rank's heads
        (partials into `qs_o` / `qs_l` and, for the peers, `qs_os` / `qs_ls`), then one
        partial exchange."""
        scr, sc = ctx.scr, ctx.stream.sc
        with sc("qsa_split_qx", 2):
            for d in qx:
                d.wait_recv()
            for d in qx:
                d.wait_send()
        self._attend_unions(ctx, l, zeros)
        with sc("qsa_split_px", 2):
            ctx.comm.exchange(
                self._split_group(
                    ctx, lambda j: scr["qs_os"].at[j - 1], scr["qs_or"], 1
                )
                + self._split_group(
                    ctx, lambda j: scr["qs_ls"].at[j - 1], scr["qs_lr"], 2
                )
            )

    def _split_combine(self, ctx: Any) -> list[jax.Array]:
        """This rank's heads: the group's partials merged by LSE (own first, then peer
        `me ^ j` for j = 1 .. S - 1), then gated (`dcp_combine`'s math and rounding,
        extended left to right past two partials; rows with no token stay 0). `nh`
        `[MB, HD]` F32, every row of a head at once. Under `skip_idle` idle requests'
        partials are never written: their rows stay 0."""
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        nh, P = self.nh(g, ex), self.union_split - 1
        n_rows = self._n_live(ctx) * ex.T if self.skip_idle else ex.MB
        live = jax.lax.broadcasted_iota(I32, (ex.MB, 1), 0) < n_rows
        lses = [scr["qs_l"][...]] + [scr["qs_lr"][j] for j in range(P)]
        outs = []
        for h in range(nh):
            ls = [x[:, h : h + 1] for x in lses]
            os_ = [scr["qs_o"][h]] + [scr["qs_or"][j, h] for j in range(P)]
            top = functools.reduce(jnp.maximum, ls)
            fin = top > -jnp.inf
            safe = jnp.where(fin, top, 0.0)
            ws = [jnp.where(fin, jnp.exp(x - safe), 0.0) for x in ls]
            tot = functools.reduce(jnp.add, ws)
            num = functools.reduce(jnp.add, [w * x for w, x in zip(ws, os_)])
            o = num / jnp.where(tot > 0, tot, 1.0)
            gated = (
                (
                    o.astype(BF16).astype(F32)
                    * jax.nn.sigmoid(scr["qf_gh"][h].astype(F32))
                    .astype(BF16)
                    .astype(F32)
                )
                .astype(BF16)
                .astype(F32)
            )
            outs.append(jnp.where(live & fin, gated, 0.0))
        return outs

    def _dcp_owned(self, ctx: Any, pos: Any) -> Any:
        """Whether this rank owns token positions `pos` (main-KV DCP: `(pos // B)
        % 2`)."""
        B = ctx.extra[POOL].shape[1]
        return jax.lax.rem(pos // B, self.dcp) == jax.lax.rem(ctx.me, self.dcp)

    def _union_width(self, ex: ExecSpec) -> int:
        """Union slots per request: every row's whole selection, 128-lane aligned."""
        return -(-(ex.T * self.budget) // 128) * 128

    def _union_scratch(self, ex: ExecSpec) -> list[ScratchReq]:
        nreq, KU, S = ex.MB // ex.T, self._union_width(ex), self.max_groups // 128
        D = max(self.dcp, 1)
        out = [
            ScratchReq("qu_code", pltpu.VMEM((S, 128), I32)),
            # Under main-KV DCP one union per pair rank (its owned groups only) at lanes
            # [r * KU, (r + 1) * KU), counts in qu_n[q, r].
            ScratchReq("qu_id", pltpu.VMEM((nreq, 1, D * KU), I32)),
            ScratchReq("qu_cd", pltpu.VMEM((nreq, 1, D * KU), I32)),
            ScratchReq("qu_n", pltpu.SMEM((nreq, D), I32)),
            ScratchReq("qu_row", pltpu.SMEM((1, KU + 128), I32)),
            ScratchReq("qu_sem", pltpu.SemaphoreType.DMA((3,))),
            ScratchReq("qu_st", pltpu.VMEM((1, 128), I32)),
        ]
        if self.union_phys:
            out += [
                ScratchReq("qu_tab", pltpu.VMEM((1, self.pps), I32)),
                ScratchReq("qu_pv", pltpu.VMEM((1, KU), I32)),
            ]
        if self.shard_index and not self.xmerge:  # `xmerge`: one merged exchange
            npr, n = self._shard_rows(ex)[0], max(ex.R - 1, 1)
            out += [
                ScratchReq("qgu_send", pltpu.VMEM((npr, 1, 2 * D * KU + 128), I32)),
                ScratchReq(
                    "qgu_recv",
                    pltpu.VMEM((self._runs(ex), npr, 1, 2 * D * KU + 128), I32),
                ),
                ScratchReq("qgu_ssem", pltpu.SemaphoreType.DMA((n,))),
                ScratchReq("qgu_rsem", pltpu.SemaphoreType.DMA((n,))),
            ]
        return out

    def _shard_rows(self, ex: ExecSpec) -> tuple[int, int, int]:
        """(requests per rank, rows per rank, exchange row width) of the sharded
        indexer."""
        nreq = self._active_nreq(ex)
        npr = max(1, -(-nreq // self._runs(ex)))
        width = (self.budget + 2) if self._need_ids() else 2
        return npr, npr * ex.T, -(-width // 128) * 128

    def _runs(self, ex: ExecSpec) -> int:
        """Request runs of the sharded indexer: one per rank, or per pair
        (`compressed_dcp`:
        both ranks of a pair score the same requests, each over its own groups)."""
        return ex.R // self.dcp if self.compressed_dcp else ex.R

    def _run(self, ctx: Any) -> Any:
        """This rank's run of requests (`_runs`)."""
        return ctx.me // self.dcp if self.compressed_dcp else ctx.me

    def _gather_runs(
        self,
        ctx: Any,
        send: Any,
        recv: Any,
        ssem: Any,
        rsem: Any,
        own_rank: bool = False,
    ) -> None:
        """All-gather every run's `send` into `recv [runs, ...]` (slot = run). Under
        `compressed_dcp` both ranks of a pair hold their run's results; only pair rank 0
        sends
        them, to every rank outside the pair, so `recv` holds one slot per run.
        `own_rank`:
        each pair rank holds the part for its pair rank (its own union) and sends it to
        the
        ranks of the same pair rank."""
        ex, me = ctx.ex, ctx.me
        recv[self._run(ctx)] = send[...]
        if ex.R == 1:
            return
        if not self.compressed_dcp:
            ctx.comm.exchange(
                ctx.comm.group_copies(lambda off: send, recv.at[me], ssem, rsem, ex.R)
            )
            return
        D = self.dcp
        descs = {
            off: pltpu.make_async_remote_copy(
                src_ref=send,
                dst_ref=recv.at[me // D],
                send_sem=ssem.at[off - 1],
                recv_sem=rsem.at[off - 1],
                device_id=(me ^ off,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for off in range(D, ex.R)  # me ^ off with off < D is the pair itself
        }
        if own_rank:
            mine = [d for off, d in descs.items() if off % D == 0]
            for d in mine:
                d.start()
            for d in mine:
                d.wait_recv()
            for d in mine:
                d.wait_send()
            return
        lead = jax.lax.rem(me, D) == 0

        @pl.when(lead)
        def _():
            for d in descs.values():
                d.start()

        for off, d in descs.items():
            pl.when(jax.lax.rem(me ^ off, D) == 0)(d.wait_recv)

        @pl.when(lead)
        def _():
            for d in descs.values():
                d.wait_send()

    def _cdcp_credit(self, ctx: Any) -> None:
        """Tell the pair rank its next score half may land here (`_cdcp_swap`)."""
        pl.semaphore_signal(
            ctx.scr["qx_credit"].at[0],
            1,
            device_id=(ctx.me ^ 1,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    @_scoped("qsa_cdcp_swap")
    def _cdcp_swap(self, ctx: Any, q: Any) -> None:
        """Swap request `q`'s score halves with the pair rank: this rank's chunks
        (scored by
        `_score_request` at `c_off = rank * NC / 2`) go to the same chunks of the peer's
        `qi_s`,
        the peer's to ours. Both send the chunks rank 0's half of the last row's visible
        groups
        spans (rank 0 owns at least as many as rank 1); slots past a rank's own count
        hold stale
        scores of groups >= n_vis, masked by the selection. A send waits for the peer's
        credit
        (`_cdcp_credit`: its previous request's selection has read the half it
        overwrites)."""
        scr, T = ctx.scr, ctx.ex.T
        NCh, CG = self.n_chunks // self.dcp, self.chunk_pages * GPK
        nv0 = self._cdcp_local_nv(ctx, ctx.extra[NVIS][q * T + T - 1], 0)
        n_x = jnp.clip((nv0 + CG - 1) // CG, 1, NCh)
        off = jax.lax.rem(ctx.me, self.dcp) * NCh

        def desc(c: Any) -> Any:
            ref = scr["qi_s"].at[pl.ds(0, T), off + c]
            return pltpu.make_async_remote_copy(
                src_ref=ref,
                dst_ref=ref,
                send_sem=scr["qx_ssem"].at[0],
                recv_sem=scr["qx_rsem"].at[0],
                device_id=(ctx.me ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def each(fn: Any) -> None:
            def body(c: Any, carry: Any) -> Any:
                fn(desc(c))
                return carry

            jax.lax.fori_loop(0, n_x, body, 0)

        pl.semaphore_wait(scr["qx_credit"].at[0], 1)
        each(lambda d: d.start())
        each(lambda d: d.wait_recv())
        each(lambda d: d.wait_send())

    def _xmerge_width(self, ex: ExecSpec) -> tuple[int, int]:
        """`xmerge`: (union payload offset, row width) of a request's merged exchange
        row: its `T` selection rows at lanes `[t * W, (t + 1) * W)` (`_shard_rows`
        width), then its union ids, codes (`D * KU` lanes each) and counts (128)."""
        WU = max(self.dcp, 1) * self._union_width(ex)
        u0 = ex.T * self._shard_rows(ex)[2]
        return u0, u0 + 2 * WU + 128

    def _shard_scratch(self, ex: ExecSpec) -> list[ScratchReq]:
        _, rows, W = self._shard_rows(ex)
        n = max(ex.R - 1, 1)
        if self.xmerge:
            npr, Wm = self._shard_rows(ex)[0], self._xmerge_width(ex)[1]
            return [
                ScratchReq("qm_send", pltpu.VMEM((npr, 1, Wm), I32)),
                ScratchReq("qm_recv", pltpu.VMEM((self._runs(ex), npr, 1, Wm), I32)),
                ScratchReq("qm_ssem", pltpu.SemaphoreType.DMA((n,))),
                ScratchReq("qm_rsem", pltpu.SemaphoreType.DMA((n,))),
            ]
        return [
            ScratchReq("qg_send", pltpu.VMEM((rows, 1, W), I32)),
            ScratchReq("qg_recv", pltpu.VMEM((self._runs(ex), rows, 1, W), I32)),
            ScratchReq("qg_ssem", pltpu.SemaphoreType.DMA((n,))),
            ScratchReq("qg_rsem", pltpu.SemaphoreType.DMA((n,))),
        ]

    # ------------------------------------------------------------ in kernel
    @_scoped("qsa_newgrp")
    def _new_group(
        self,
        ctx: Any,
        l: Any,  # noqa: E741
        q: int,
        raw_q: jax.Array,
        bank: Any = None,
    ) -> jax.Array:
        """Compressed key of request `q`'s group completed this step; writes its
        outputs. `bank`: its loads were issued ahead (`_xreq_loads`) into that bank."""
        scr, g, T = ctx.scr, ctx.g, ctx.ex.T
        c0 = ctx.extra[CTXQ][q]
        if bank is not None:
            for cp in self._xreq_loads(ctx, l, q, bank)[:2]:
                cp.wait()
            ring = scr["qx_ring"][bank].astype(F32)
            rope = scr["qx_rope"][bank]
        else:
            loads = [
                pltpu.make_async_copy(src, dst, scr["qc_sem"].at[i])
                for src, dst, i in (
                    (ctx.extra[RING].at[self.row_base(ctx, l) + q], scr["qc_ring"], 0),
                    (ctx.extra[ROPE_CK].at[q], scr["qc_rope"], 1),
                )
            ]
            for cp in loads:
                cp.start()
                if not self.async_dma:
                    cp.wait()
            if self.async_dma:  # VLLM_TPU_MK_QSEL_ASYNC: both in flight, waited once
                for cp in loads:
                    cp.wait()
            ring = scr["qc_ring"][...].astype(F32)
            rope = None
        p3 = c0 + jax.lax.rem(3 - jax.lax.rem(c0, 4) + 4, 4)  # first position = 3 mod 4
        j0 = p3 - 3
        acc: Any = None
        for j in range(
            4
        ):  # sequential f32 sum: one fixed order, mirrored by the reference
            pos = j0 + j
            cur = pick_row(raw_q, pos - c0)
            old = pick_row(ring, jax.lax.rem(pos, 8))
            m = jnp.where(pos >= c0, cur, old)
            acc = m if acc is None else acc + m
        pooled = rnd(acc * 0.25)
        if rope is None:
            rope = scr["qc_rope"][...]
        cos, sin = rope[:, : self.rot // 2], rope[:, self.rot // 2 : self.rot]
        ck = ix.index_rope(
            rmsnorm(pooled, ctx.sm(ctx._slot, "qsa_ikn"), g.eps, zero_centered=True),
            cos,
            sin,
            self.rot,
            pltpu.bitcast,
        )
        scr["qc_ck"][...] = ck.astype(BF16)
        # Ring: lane l keeps the newest position = l (mod 8) below end = ctx + T.
        end = c0 + T
        lane = jax.lax.broadcasted_iota(I32, (8, 1), 0)
        p_l = end - 8 + jax.lax.rem(lane - jax.lax.rem(end - 8, 8) + 16, 8)
        cur_rows = jnp.zeros((8, ix.IDX_DIM), F32)
        for t in range(T):
            cur_rows = jnp.where(p_l == c0 + t, raw_q[t : t + 1], cur_rows)
        scr["qc_rnew"][...] = jnp.where(p_l >= c0, cur_rows, ring).astype(BF16)
        o = ctx.stream.sp.module_ord(l, self.name)
        stores = [
            # `async_dma`: one semaphore per store (both in flight at once).
            pltpu.make_async_copy(
                src,
                ctx.O[dst].at[o, q],
                scr["qc_sem"].at[2 + i if self.async_dma else 2],
            )
            for i, (src, dst) in enumerate(
                ((scr["qc_ck"], CK_NEW), (scr["qc_rnew"], RING_NEW))
            )
        ]
        for cp in stores:
            cp.start()
            if not self.async_dma:
                cp.wait()
        if self.async_dma:
            for cp in stores:
                cp.wait()
        return ck, p3 // 4

    def _recent_micro(self, ctx: Any, l: Any, q: Any) -> Any:  # noqa: E741
        """Micro-page of request `q`'s group `g_a` (its recent tile's old members)."""
        ga = ctx.extra[CTXQ][q] // 4
        per_page = ctx.extra[POOL].shape[1] // MICRO
        shift = per_page.bit_length() - 1
        cshift = shift + self.dcp.bit_length() - 1  # DCP: a column covers `dcp * B`
        qb = self.tab_base(ctx, l) + q
        return self.tables(ctx)[1][qb, ga >> cshift] * per_page + (ga & (per_page - 1))

    def _xreq_loads(self, ctx: Any, l: Any, q: Any, bank: Any) -> list:  # noqa: E741
        """`xreq_loads` (VLLM_TPU_MK_QSA_XREQ_PREFETCH bit 1): request `q`'s loads of
        the request loop (raw ring row, RoPE row for `_new_group`; `g_a`'s pool rows for
        `_recent_tile`) into `bank`."""
        scr = ctx.scr
        per_page = ctx.extra[POOL].shape[1] // MICRO
        shift = per_page.bit_length() - 1
        micro = self._recent_micro(ctx, l, q)
        return [
            pltpu.make_async_copy(src, dst.at[bank], scr["qx_sem"].at[3 * bank + i])
            for i, (src, dst) in enumerate(
                (
                    (ctx.extra[RING].at[self.row_base(ctx, l) + q], scr["qx_ring"]),
                    (ctx.extra[ROPE_CK].at[q], scr["qx_rope"]),
                    (
                        ctx.extra[POOL].at[
                            micro >> shift,
                            pl.ds((micro & (per_page - 1)) * MICRO, MICRO),
                        ],
                        scr["qx_old"],
                    ),
                )
            )
        ]

    def _issue_xreq_loads(self, ctx: Any, l: Any, n_loop: Any) -> None:  # noqa: E741
        """Start every live request's `xreq_loads`, request `q` into bank `q`."""
        for q in range(ctx.ex.MB // ctx.ex.T):

            @pl.when(q < n_loop)
            def _(q=q):
                for cp in self._xreq_loads(ctx, l, q, q):
                    cp.start()

    @_scoped("qsa_recent")
    def _recent_tile(self, ctx: Any, l: Any, q: int, bank: Any = None) -> None:  # noqa: E741
        """K / V of the 8 positions from `4 (ctx // 4)` in pool units (FP8 values,
        unscaled, as
        `attend_row`'s `recent` expects): old members from the pool, the step's tokens
        FP8-quantised from `qf_kv` (stock write-then-read). `bank`: the pool rows were
        loaded ahead (`_xreq_loads`) into that bank."""
        ex, scr, T = ctx.ex, ctx.scr, ctx.ex.T
        c0 = ctx.extra[CTXQ][q]
        ga = c0 // 4
        per_page = ctx.extra[POOL].shape[1] // MICRO
        shift = per_page.bit_length() - 1
        old = scr["qc_old"]
        if bank is None:
            cshift = (
                shift + self.dcp.bit_length() - 1
            )  # DCP: a column covers `dcp * B` tokens
            qb = self.tab_base(ctx, l) + q
            micro = self.tables(ctx)[1][qb, ga >> cshift] * per_page + (
                ga & (per_page - 1)
            )
            cp = pltpu.make_async_copy(
                ctx.extra[POOL].at[
                    micro >> shift, pl.ds((micro & (per_page - 1)) * MICRO, MICRO)
                ],
                scr["qc_old"],
                scr["qc_sem"].at[0],
            )
            cp.start()
            cp.wait()
        else:  # issued ahead (`_xreq_loads`)
            self._xreq_loads(ctx, l, q, bank)[2].wait()
            old = scr["qx_old"].at[bank]
        sk, sv = ctx.extra[SCALES][0], ctx.extra[SCALES][1]
        k8, v8 = _unpack_kv(old, self.offset(ctx, l), ex.interpret)
        pad = jnp.zeros((4, 256), F32)
        k_old = jnp.concatenate([k8.astype(F32), pad], axis=0)
        v_old = jnp.concatenate([v8.astype(F32), pad], axis=0)
        if self.loop_requests:
            kv = scr["qc_kvq"][q]
        else:
            kv = scr["qf_kv"][q * T : (q + 1) * T].astype(F32)
        k_cur, v_cur = pool_units(kv[:, :256], sk), pool_units(kv[:, 256:], sv)
        pos = 4 * ga + jax.lax.broadcasted_iota(I32, (8, 1), 0)
        k_t = jnp.where(pos < c0, k_old, 0.0)
        v_t = jnp.where(pos < c0, v_old, 0.0)
        for t in range(T):
            k_t = jnp.where(pos == c0 + t, k_cur[t : t + 1], k_t)
            v_t = jnp.where(pos == c0 + t, v_cur[t : t + 1], v_t)
        if self.dcp > 1:  # the pair rank's slots: its pool rows / tokens, scored there
            own = self._dcp_owned(ctx, pos)
            k_t, v_t = jnp.where(own, k_t, 0.0), jnp.where(own, v_t, 0.0)
        scr["qc_rk"][q] = k_t
        scr["qc_rv"][q] = v_t

    def _select(self, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        MB, T, K, G = ex.MB, ex.T, self.budget, self.max_groups
        S, rot = G // 128, self.rot
        ctx._slot = slot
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
        nreq = MB // T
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
        cdcp = self.compressed_dcp
        if cdcp:  # score position -> group id (`_cdcp_gid`)
            gid = self._cdcp_gid(ctx, gid)

        def select_rows(lo: Any, n: int, s0: Any) -> None:
            """Thresholds and compaction of rows `[lo, lo + n)`; scores at
            `qi_s[s0 …]`.
            """
            rid = jax.lax.broadcasted_iota(I32, (n, 1, 1), 0) + lo
            nv = jnp.zeros((n, 1, 1), I32)
            for i in range(n):  # `lo` may be traced (`loop_requests`)
                nv = jnp.where(rid == lo + i, ctx.extra[NVIS][lo + i], nv)
            ids = jax.lax.broadcasted_iota(
                I32, (n, S, 128), 1
            ) * 128 + jax.lax.broadcasted_iota(I32, (n, S, 128), 2)
            if cdcp:
                ids = self._cdcp_gid(ctx, ids)
            # VLLM_TPU_MK_QSA_THR_FAST "h" / "c" / "r": static score-row tiers (not
            # under compressed_dcp, whose score positions are not in group order).
            RS = S // NC
            use_tiers = (self.thr_tiers or self.cmp_tiers) and not cdcp
            tiers_all = self._thr_tiers(S, RS) if use_tiers else ()
            tiers = tiers_all if self.thr_tiers else ()
            ctiers = tiers_all if self.cmp_tiers else ()
            if cdcp and n % self.dcp == 0:
                # Both pair ranks hold every row's scores: each finds the thresholds of
                # its
                # share of the rows (the bisection is most of the selection) and the
                # pair swaps
                # them (rows are disjoint across requests: no overwrite hazard).
                h = n // self.dcp
                o = jax.lax.rem(ctx.me, self.dcp) * h
                rid_h = jax.lax.broadcasted_iota(I32, (h, 1, 1), 0)
                nv_h = jnp.zeros((h, 1, 1), I32)
                for i in range(h):
                    nv_h = jnp.where(rid_h == i, ctx.extra[NVIS][lo + o + i], nv_h)
                ids_h = ids[:h]
                sc = pltpu.bitcast(
                    scr["qi_s"][pl.ds(s0 + o, h)].reshape(h, S, 128), I32
                )
                with ctx.stream.sc("qsa_thr", 2):
                    thr, tmax = ix.thresholds(
                        jnp.where(ids_h < nv_h, sc, -1),
                        ids_h,
                        nv_h,
                        K,
                        G,
                        fast=self.fast_thr,
                        **self.thr_kw,
                    )
                scr["qi_th"][pl.ds(lo + o, h)] = jnp.broadcast_to(thr, (h, 1, 128))
                scr["qi_tm"][pl.ds(lo + o, h)] = jnp.broadcast_to(tmax, (h, 1, 128))
                with ctx.stream.sc("qsa_cdcp_thx", 2):
                    xs = [
                        pltpu.make_async_remote_copy(
                            src_ref=scr[k].at[pl.ds(lo + o, h)],
                            dst_ref=scr[k].at[pl.ds(lo + o, h)],
                            send_sem=scr["qx_ssem"].at[1],
                            recv_sem=scr["qx_rsem"].at[1],
                            device_id=(ctx.me ^ 1,),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                        for k in ("qi_th", "qi_tm")
                    ]
                    ctx.comm.exchange(xs)
            elif tiers:  # VLLM_TPU_MK_QSA_THR_FAST "h" / "r"

                def scan_thr(Sx: int) -> Any:
                    """Thresholds of rows [lo, lo + n) over score rows [0, Sx): the
                    rows past the tier are invisible (-1) and count nothing."""
                    sc = pltpu.bitcast(
                        scr["qi_s"][pl.ds(s0, n), pl.ds(0, Sx // RS)].reshape(
                            n, Sx, 128
                        ),
                        I32,
                    )
                    idx = ids[:, :Sx]
                    return ix.thresholds(
                        jnp.where(idx < nv, sc, -1),
                        idx,
                        nv,
                        K,
                        G,
                        fast=self.fast_thr,
                        **self.thr_kw,
                    )

                nvm = ctx.extra[NVIS][lo]
                for i in range(1, n):
                    nvm = jnp.maximum(nvm, ctx.extra[NVIS][lo + i])
                with ctx.stream.sc("qsa_thr", 2):
                    thr, tmax = self._by_tier(nvm, tiers, scan_thr)
                scr["qi_th"][pl.ds(lo, n)] = jnp.broadcast_to(thr, (n, 1, 128))
                scr["qi_tm"][pl.ds(lo, n)] = jnp.broadcast_to(tmax, (n, 1, 128))
            else:
                sc = pltpu.bitcast(scr["qi_s"][pl.ds(s0, n)].reshape(n, S, 128), I32)
                bits = jnp.where(ids < nv, sc, -1)
                with ctx.stream.sc("qsa_thr", 2):
                    thr, tmax = ix.thresholds(
                        bits, ids, nv, K, G, fast=self.fast_thr, **self.thr_kw
                    )
                scr["qi_th"][pl.ds(lo, n)] = jnp.broadcast_to(thr, (n, 1, 128))
                scr["qi_tm"][pl.ds(lo, n)] = jnp.broadcast_to(tmax, (n, 1, 128))
            scr["qi_nv"][pl.ds(lo, n)] = jnp.broadcast_to(nv, (n, 1, 128))
            need_ids = self._need_ids()
            skip_qi_ids = self._skip_qi_ids()
            if need_ids:
                consts: Any = ix.compact_consts(S, K)
                lid = consts[-1]
            else:
                consts = None
                lid = jax.lax.broadcasted_iota(
                    I32, (S, 128), 0
                ) * 128 + jax.lax.broadcasted_iota(I32, (S, 128), 1)
            # selection masks by group id; compaction yields positions (mapped below)
            if cdcp:
                lid = self._cdcp_gid(ctx, lid)
            scr["qi_z"][...] = jnp.zeros((1, 128), I32)
            if self.union_attn:
                scr["qu_code"][...] = jnp.zeros((S, 128), I32)

            def row(r: Any, carry: Any) -> Any:
                nvr = scr["qi_nv"][r][:, :1]
                ga = ctx.extra[CTXQ][r // T] // 4
                b = jnp.where(
                    lid < nvr,
                    pltpu.bitcast(scr["qi_s"][r - lo + s0].reshape(S, 128), I32),
                    -1,
                )
                th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                ov = nvr > K
                sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (~ov & (b >= 0))
                # Recent groups (>= g_a) leave the pool path; remember whether g_a was
                # selected.
                scr["qc_sga"][r] = jnp.sum((sel & (lid == ga)).astype(I32))
                s2 = sel & (lid < ga)
                kept = jnp.sum(s2.astype(I32))
                if (
                    self.union_attn
                ):  # row bit r - lo of every pool-path group it selects
                    scr["qu_code"][...] = scr["qu_code"][...] | jnp.where(
                        s2, jnp.left_shift(1, r - lo), 0
                    )
                if need_ids:
                    bp = jnp.where(lid < ga, b, -1)
                    b2 = jnp.where(s2, bp, -1)
                    pos = ix.compact_row(
                        b2,
                        jnp.zeros((1, 1), I32),
                        jnp.zeros((1, 1), I32) + G,
                        jnp.zeros((1, 1), I32) + kept,
                        K,
                        consts,
                    )
                    scr["qi_id"][r] = self._cdcp_gid(ctx, pos) if cdcp else pos
                    if not skip_qi_ids:
                        self._start_ids_copies(ctx, r)
                scr["qi_kvl"][r] = 4 * kept
                return carry

            def row_tiered(r: Any, carry: Any) -> Any:
                """`row` over the smallest static tier of score rows holding row
                `r`'s visible groups (VLLM_TPU_MK_QSA_THR_FAST "c" / "r"; no
                compressed-key DCP): the rows past it are invisible and select
                nothing, so the selection and its order are `row`'s."""
                nvr = scr["qi_nv"][r][:, :1]
                ga = ctx.extra[CTXQ][r // T] // 4
                th, tm = scr["qi_th"][r][:, :1], scr["qi_tm"][r][:, :1]
                ov = nvr > K

                def scan(Sx: int) -> Any:
                    if need_ids:
                        cx: Any = ix.compact_consts(Sx, K)
                        lx = cx[-1]
                    else:
                        cx = None
                        lx = jax.lax.broadcasted_iota(
                            I32, (Sx, 128), 0
                        ) * 128 + jax.lax.broadcasted_iota(I32, (Sx, 128), 1)
                    sc = scr["qi_s"][r - lo + s0, pl.ds(0, Sx // RS)].reshape(Sx, 128)
                    b = jnp.where(lx < nvr, pltpu.bitcast(sc, I32), -1)
                    sel = (ov & ((b > th) | ((b == th) & (lx <= tm)))) | (
                        ~ov & (b >= 0)
                    )
                    scr["qc_sga"][r] = jnp.sum((sel & (lx == ga)).astype(I32))
                    s2 = sel & (lx < ga)
                    kept = jnp.sum(s2.astype(I32))
                    if self.union_attn:
                        rows_ = pl.ds(0, Sx)
                        scr["qu_code"][rows_] = scr["qu_code"][rows_] | jnp.where(
                            s2, jnp.left_shift(1, r - lo), 0
                        )
                    if need_ids:
                        b2 = jnp.where(s2, jnp.where(lx < ga, b, -1), -1)
                        pos = ix.compact_row(
                            b2,
                            jnp.zeros((1, 1), I32),
                            jnp.zeros((1, 1), I32) + G,
                            jnp.zeros((1, 1), I32) + kept,
                            K,
                            cx,
                        )
                        scr["qi_id"][r] = pos
                        if not skip_qi_ids:
                            self._start_ids_copies(ctx, r)
                    return kept

                kept = self._by_tier(ctx.extra[NVIS][r], ctiers, scan)
                scr["qi_kvl"][r] = 4 * kept
                return carry

            with ctx.stream.sc("qsa_rowsel", 2):
                jax.lax.fori_loop(lo, lo + n, row_tiered if ctiers else row, 0)
                if self.async_dma and need_ids and not skip_qi_ids:
                    self._wait_ids_copies(ctx, n)
            if (
                self.union_attn
            ):  # per-request call: rows [lo, lo + T) are request lo // T
                KU, D = self._union_width(ex), max(self.dcp, 1)
                with ctx.stream.sc("qsa_ucompact", 2):
                    # Main-KV DCP: one union per pair rank over the groups it owns
                    # (group g
                    # lives on rank (g // groups-per-page) % D), each compacted
                    # ascending.
                    code_all = scr["qu_code"][...]
                    gpp = ctx.extra[POOL].shape[1] // ua.MICRO
                    gidx = jax.lax.broadcasted_iota(
                        I32, (S, 128), 0
                    ) * 128 + jax.lax.broadcasted_iota(I32, (S, 128), 1)
                    if (
                        cdcp
                    ):  # each rank's groups are one ascending half: ids map in order
                        gidx = self._cdcp_gid(ctx, gidx)
                    # Under `compressed_dcp` both pair ranks hold the request: each
                    # builds only
                    # its own union (the one it attends), and `_exchange_unions` sends
                    # it to the
                    # ranks of the same pair rank.
                    for r in [jax.lax.rem(ctx.me, D)] if cdcp else range(D):
                        code = (
                            code_all
                            if D == 1
                            else jnp.where(
                                jax.lax.rem(gidx // gpp, D) == r, code_all, 0
                            )
                        )
                        ids, codes, nu = ua.compact_union(
                            code,
                            KU,
                            ua.union_consts(S, KU),
                            t1=(T == 1),
                            fast=self.fast_thr,
                        )
                        if cdcp:
                            ids = self._cdcp_gid(ctx, ids)
                        at = pl.multiple_of(r * KU, 128) if cdcp else r * KU
                        scr["qu_id"][lo // T, :, pl.ds(at, KU)] = ids
                        scr["qu_cd"][lo // T, :, pl.ds(at, KU)] = codes
                        scr["qu_n"][lo // T, r] = jnp.sum(nu)

        self.load_tables(ctx, l)
        npr = self._shard_rows(ex)[0] if self.shard_index else nreq
        c_off = jax.lax.rem(ctx.me, self.dcp) * (NC // self.dcp) if cdcp else 0
        if cdcp:  # the first swap's credit (when the pair has a request this layer)
            if self.shard_index:
                pl.when(self._run(ctx) * npr < nreq)(lambda: self._cdcp_credit(ctx))
            else:
                self._cdcp_credit(ctx)

        def score_merge(
            q: Any, qr: Any, ck: Any, gc: Any, first: Any, last: Any
        ) -> None:
            """Request `q`'s scores (this rank's groups, then the pair's under
            `compressed_dcp`)
            with the completed group's fresh key in its stale cached column; then
            selected."""
            self._score_request(
                ctx,
                q,
                qr,
                self.tab_base(ctx, l),
                row0=0,
                first=first,
                last=last,
                c_off=c_off,
            )
            if cdcp:
                self._cdcp_swap(ctx, q)
            s_new = ix.score_rows(
                qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
            )
            scr["qi_s"][0:T] = jnp.where(
                gid == gc, s_new[:, :1].reshape(T, 1, 1, 1), scr["qi_s"][0:T]
            )
            select_rows(q * T, T, 0)
            if cdcp:  # this request's scores are read: the pair may send the next one
                if isinstance(last, bool):
                    if not last:
                        self._cdcp_credit(ctx)
                else:
                    pl.when(jnp.logical_not(last))(lambda: self._cdcp_credit(ctx))

        if self.loop_requests:
            for q in range(nreq):  # static stores into the request-major copies
                scr["qc_irq"][q] = raw[q * T : (q + 1) * T]
                scr["qc_kvq"][q] = scr["qf_kv"][q * T : (q + 1) * T].astype(F32)
            # `skip_idle`: the loop stops after the last live request.
            n_loop = self._n_live(ctx) if self.skip_idle else nreq

            xl = self.xreq_loads

            def req(q: Any, carry: Any) -> Any:
                bank = q if xl else None
                ck, gc = self._new_group(ctx, l, q, scr["qc_irq"][q], bank)

                def own() -> None:
                    score_merge(
                        q,
                        scr["qi_q"][q].astype(BF16),
                        ck,
                        gc,
                        jax.lax.rem(q, npr) == 0,
                        # The last request of a run stops the key prefetch (`n_loop`:
                        # the last live one under `skip_idle`).
                        (jax.lax.rem(q, npr) == npr - 1) | (q == n_loop - 1),
                    )

                if self.shard_index:
                    pl.when(q // npr == self._run(ctx))(own)
                else:
                    own()
                self._recent_tile(ctx, l, q, bank)
                return carry

            if xl:  # every live request's loads, one bank each, before the loop
                self._issue_xreq_loads(ctx, l, n_loop)
            jax.lax.fori_loop(0, n_loop, req, 0)
            if self.shard_index:
                self._exchange_selection(ctx)
        elif self.shard_index:
            # Each rank scores and selects its own run of `npr` requests; every rank
            # still
            # builds every request's completed group (outputs) and recent tile (its KV
            # head).
            for q in range(nreq):
                ck, gc = self._new_group(ctx, l, q, raw[q * T : (q + 1) * T])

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

                self._recent_tile(ctx, l, q)
            self._exchange_selection(ctx)
        for q in range(0 if self.shard_index or self.loop_requests else nreq):
            qr = scr["qi_q"][q].astype(BF16)
            if cdcp:
                ck, gc = self._new_group(ctx, l, q, raw[q * T : (q + 1) * T])
                score_merge(q, qr, ck, gc, q == 0, q == nreq - 1)
                self._recent_tile(ctx, l, q)
                continue
            s0 = 0 if self.per_request_scores else q * T
            self._score_request(
                ctx, q, qr, self.tab_base(ctx, l), last=q == nreq - 1, row0=s0
            )
            ck, gc = self._new_group(ctx, l, q, raw[q * T : (q + 1) * T])
            s_new = ix.score_rows(
                qr, jnp.broadcast_to(ck.astype(BF16), (8, ix.IDX_DIM))
            )[:, :1]
            rows = slice(s0, s0 + T)
            # The completed group's fresh key replaces its stale cached column.
            scr["qi_s"][rows] = jnp.where(
                gid == gc, s_new.reshape(T, 1, 1, 1), scr["qi_s"][rows]
            )
            self._recent_tile(ctx, l, q)
            if (
                self.per_request_scores
            ):  # select this request's rows before the next scores
                select_rows(q * T, T, 0)
        if not self.per_request_scores:
            select_rows(0, MB, 0)
        for c in outs:
            c.wait()
        if (
            self.debug
        ):  # the kernel's queries and pool-path ids; g_a's flag in id slot K-1
            from .qsa_full_b import DBG_IDS, DBG_IQ

            for h in range(ix.IDX_HEADS):
                scr["qi_dbg"][:, h * ix.IDX_DIM : (h + 1) * ix.IDX_DIM] = iq[h]
            o = ctx.stream.sp.module_ord(l, self.name)
            for src, dst in ((scr["qi_dbg"], DBG_IQ), (scr["qi_id"], DBG_IDS)):
                c = pltpu.make_async_copy(
                    src, ctx.O[dst].at[o, pl.ds(0, MB)], scr["qi_sem"].at[0]
                )
                c.start()
                c.wait()

    def _ids_copies(self, ctx: Any, r: Any) -> list:
        """Row `r`'s pool-path ids (`qi_id`) and the zero tail into the SMEM table
        `qi_ids`."""
        scr, K = ctx.scr, self.budget
        return [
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

    def _start_ids_copies(self, ctx: Any, r: Any) -> None:
        """Start row `r`'s `_ids_copies` (and wait them unless `async_dma`)."""
        cs = self._ids_copies(ctx, r)
        for c in cs:
            c.start()
        if not self.async_dma:
            for c in cs:
                c.wait()

    def _wait_ids_copies(self, ctx: Any, n: Any) -> None:
        """`async_dma` (VLLM_TPU_MK_QSEL_ASYNC): retire `n` rows' `_ids_copies`
        (equal-sized copies per semaphore; the rows' destinations are distinct, so their
        order is unobservable)."""

        def body(i: Any, carry: Any) -> Any:
            for c in self._ids_copies(ctx, 0):
                c.wait()
            return carry

        jax.lax.fori_loop(0, n, body, 0)

    @_scoped("qsa_selx")
    def _exchange_selection(self, ctx: Any) -> None:
        """All-gather the sharded indexer's per-row results: pool-path ids (`qi_id` and
        its
        SMEM copy `qi_ids`), `qi_kvl` and the `g_a` flag `qc_sga`. Each rank sends its
        run of
        rows (lanes `[0, K)` ids, `K` length, `K + 1` flag) to every peer's slot `me`;
        int32
        throughout, so the gathered selection is the owner's exactly."""
        if self.xmerge:
            self._exchange_merged(ctx)
            return
        ex, scr, K, T, MB = ctx.ex, ctx.scr, self.budget, ctx.ex.T, ctx.ex.MB
        npr, rows, W = self._shard_rows(ex)
        lane = jax.lax.broadcasted_iota(I32, (1, W), 1)
        lo = self._run(ctx) * rows
        scr["qi_z"][...] = jnp.zeros((1, 128), I32)  # set by select_rows only on owners

        need_ids = self._need_ids()
        skip_qi_ids = self._skip_qi_ids()

        def pack(i: Any, carry: Any) -> Any:
            r = jnp.minimum(lo + i, MB - 1)  # past the last request: never read
            if need_ids:
                scr["qg_send"][i, :, pl.ds(0, K)] = scr["qi_id"][r]
                head = jnp.where(lane == K, scr["qi_kvl"][r], 0)
                scr["qg_send"][i] = jnp.where(
                    lane < K,
                    scr["qg_send"][i],
                    jnp.where(lane == K + 1, scr["qc_sga"][r], head),
                )
            else:
                scr["qg_send"][i] = jnp.where(
                    lane == 0,
                    scr["qi_kvl"][r],
                    jnp.where(lane == 1, scr["qc_sga"][r], 0),
                )
            return carry

        jax.lax.fori_loop(0, rows, pack, 0)
        self._gather_runs(
            ctx, scr["qg_send"], scr["qg_recv"], scr["qg_ssem"], scr["qg_rsem"]
        )

        def unpack(r: Any, carry: Any) -> Any:
            o = r // T // npr
            row = scr["qg_recv"][o, r - o * rows]
            if need_ids:
                scr["qi_id"][r] = row[:, :K]
                scr["qi_kvl"][r] = jnp.sum(jnp.where(lane == K, row, 0))
                scr["qc_sga"][r] = jnp.sum(jnp.where(lane == K + 1, row, 0))
                if not skip_qi_ids:
                    self._start_ids_copies(ctx, r)
            else:
                scr["qi_kvl"][r] = jnp.sum(jnp.where(lane == 0, row, 0))
                scr["qc_sga"][r] = jnp.sum(jnp.where(lane == 1, row, 0))
            return carry

        jax.lax.fori_loop(0, MB, unpack, 0)
        if self.async_dma and need_ids and not skip_qi_ids:
            self._wait_ids_copies(ctx, MB)
        if self.union_attn:
            self._exchange_unions(ctx)

    def _exchange_merged(self, ctx: Any) -> None:
        """`xmerge` (VLLM_TPU_MK_QSA_XMERGE): `_exchange_selection` and
        `_exchange_unions` as one all-gather. Request `i` of this rank's run sends one
        row (`_xmerge_width`): its `T` selection rows (the same lanes as `qg_send`) and
        its union (the same lanes as `qgu_send`, offset `u0`); unpacked into the same
        scratch as the two exchanges. int32 copies only, so every rank receives the
        owner's bytes."""
        ex, scr, K, T, MB = ctx.ex, ctx.scr, self.budget, ctx.ex.T, ctx.ex.MB
        nreq = MB // T
        npr, rows, WS = self._shard_rows(ex)
        u0, _ = self._xmerge_width(ex)
        D = max(self.dcp, 1)
        W = D * self._union_width(ex)
        lane = jax.lax.broadcasted_iota(I32, (1, WS), 1)
        ulane = jax.lax.broadcasted_iota(I32, (1, 2 * W + 128), 1)
        run = self._run(ctx)
        send, recv = scr["qm_send"], scr["qm_recv"]
        scr["qi_z"][...] = jnp.zeros((1, 128), I32)  # set by select_rows only on owners
        need_ids, skip_qi_ids = self._need_ids(), self._skip_qi_ids()
        K0 = K if need_ids else 0  # lane of `qi_kvl` (`qc_sga` is the next)

        def pack(i: Any, carry: Any) -> Any:
            for t in range(T):
                # past the last request: never read
                r = jnp.minimum(run * rows + i * T + t, MB - 1)
                at = t * WS
                if need_ids:
                    send[i, :, pl.ds(at, K)] = scr["qi_id"][r]
                head = jnp.where(lane == K0, scr["qi_kvl"][r], 0)
                send[i, :, pl.ds(at, WS)] = jnp.where(
                    lane < K0,
                    send[i, :, pl.ds(at, WS)],
                    jnp.where(lane == K0 + 1, scr["qc_sga"][r], head),
                )
            q = jnp.minimum(run * npr + i, nreq - 1)  # past the last request: unread
            send[i, :, pl.ds(u0, W)] = scr["qu_id"][q]
            send[i, :, pl.ds(u0 + W, W)] = scr["qu_cd"][q]
            nl = jnp.zeros((1, 128), I32)
            for d in range(D):
                nl = jnp.where(ulane[:, :128] == d, scr["qu_n"][q, d], nl)
            send[i, :, pl.ds(u0 + 2 * W, 128)] = nl
            return carry

        jax.lax.fori_loop(0, npr, pack, 0)
        self._gather_runs(ctx, send, recv, scr["qm_ssem"], scr["qm_rsem"])

        def unpack(q: Any, carry: Any) -> Any:
            o = q // npr
            j = q - o * npr
            for t in range(T):
                r = q * T + t
                row = recv[o, j, :, pl.ds(t * WS, WS)]
                scr["qi_kvl"][r] = jnp.sum(jnp.where(lane == K0, row, 0))
                scr["qc_sga"][r] = jnp.sum(jnp.where(lane == K0 + 1, row, 0))
                if need_ids:
                    scr["qi_id"][r] = row[:, :K]
                    if not skip_qi_ids:
                        self._start_ids_copies(ctx, r)
            urow = recv[o, j, :, pl.ds(u0, 2 * W + 128)]
            scr["qu_id"][q] = urow[:, :W]
            scr["qu_cd"][q] = urow[:, W : 2 * W]
            for d in range(D):
                scr["qu_n"][q, d] = jnp.sum(jnp.where(ulane == 2 * W + d, urow, 0))
            return carry

        jax.lax.fori_loop(0, nreq, unpack, 0)
        if self.async_dma and need_ids and not skip_qi_ids:
            self._wait_ids_copies(ctx, MB)

    @_scoped("qsa_ux")
    def _exchange_unions(self, ctx: Any) -> None:
        """All-gather the owners' per-request unions (ids, row codes, count; int32)."""
        ex, scr = ctx.ex, ctx.scr
        nreq, KU = ex.MB // ex.T, self._union_width(ex)
        npr = self._shard_rows(ex)[0]
        D = max(self.dcp, 1)
        W = D * KU
        lane = jax.lax.broadcasted_iota(I32, (1, 2 * W + 128), 1)

        def pack(i: Any, carry: Any) -> Any:
            q = jnp.minimum(
                self._run(ctx) * npr + i, nreq - 1
            )  # past the last request: never read
            scr["qgu_send"][i, :, pl.ds(0, W)] = scr["qu_id"][q]
            scr["qgu_send"][i, :, pl.ds(W, W)] = scr["qu_cd"][q]
            nl = jnp.zeros((1, 128), I32)
            for r in range(D):
                nl = jnp.where(lane[:, :128] == r, scr["qu_n"][q, r], nl)
            scr["qgu_send"][i, :, pl.ds(2 * W, 128)] = nl
            return carry

        jax.lax.fori_loop(0, npr, pack, 0)
        self._gather_runs(
            ctx,
            scr["qgu_send"],
            scr["qgu_recv"],
            scr["qgu_ssem"],
            scr["qgu_rsem"],
            own_rank=True,
        )

        def unpack(q: Any, carry: Any) -> Any:
            o = q // npr
            row = scr["qgu_recv"][o, q - o * npr]
            scr["qu_id"][q] = row[:, :W]
            scr["qu_cd"][q] = row[:, W : 2 * W]
            for r in range(D):
                scr["qu_n"][q, r] = jnp.sum(jnp.where(lane == 2 * W + r, row, 0))
            return carry

        jax.lax.fori_loop(0, nreq, unpack, 0)

    def _recent_ok(self, ctx: Any, r: Any, s: Any) -> Any:
        """Row `r`'s valid recent-tile slots `s`: causal, its partial group, and `g_a`
        when
        complete for the row and selected (the per-row attention's `ok`)."""
        ex, scr, T = ctx.ex, ctx.scr, ctx.ex.T
        q = r // T
        c0 = ctx.extra[CTXQ][q]
        ga = c0 // 4
        p_r = c0 + r - q * T
        n_r, tail = ctx.extra[NVIS][r], ctx.extra[TAIL][r]
        pos = 4 * ga + s
        grp = pos // 4
        part = (grp == n_r) & (tail > 0)
        full = (grp == ga) & (ga < n_r) & (scr["qc_sga"][r] > 0)
        ok = (r < ex.B) & (pos <= p_r) & (part | full)
        if self.union_split:  # the last group rank (the fewest tiles) attends it
            return ok & (jax.lax.rem(ctx.me, self.union_split) == self.union_split - 1)
        return ok & self._dcp_owned(ctx, pos) if self.dcp > 1 else ok

    def _attend_unions(
        self,
        ctx: Any,
        l: Any,  # noqa: E741
        zeros: tuple,
    ) -> list[jax.Array]:
        """Every request's rows over the union of their selections (`union_attn`)."""
        ex, scr, g, T = ctx.ex, ctx.scr, ctx.g, ctx.ex.T
        nh, KU, nreq = self.nh(g, ex), self._union_width(ex), ex.MB // ex.T
        rows = jax.lax.broadcasted_iota(I32, (ex.MB, 1), 0)
        srow = jax.lax.broadcasted_iota(I32, (1, 8), 1)
        scol = jax.lax.broadcasted_iota(I32, (8, 1), 0)

        sc = ctx.stream.sc

        rk = jax.lax.rem(ctx.me, self.dcp) if self.dcp > 1 else 0
        uoff = pl.multiple_of(rk * KU, 128) if self.dcp > 1 else 0

        def req(q: Any, outs: Any) -> Any:
            # This rank's union: under DCP only the groups it owns (the pair rank's rows
            # are
            # neither streamed nor scored here).
            src = scr["qu_id"].at[q, :, pl.ds(uoff, KU)]
            n_u = scr["qu_n"][q, rk]
            with sc("qsa_u_ids", 2):
                if self.union_phys:
                    # The request's main-table row, then its union ids -> physical
                    # micro-page ids for
                    # every slot a tile reads (< ceil(n / 64) * 64 <= ceil(n / 128) *
                    # 128).
                    o = ctx.stream.sp.module_ord(l, self.name) if self.n_layers else 0
                    cp = pltpu.make_async_copy(
                        ctx.extra[MTAB].at[o, pl.ds(q, 1)],
                        scr["qu_tab"],
                        scr["qu_sem"].at[2],
                    )
                    cp.start()
                    cp.wait()
                    per_page = ctx.extra[POOL].shape[1] // ua.MICRO
                    tab = scr["qu_tab"][...]

                    def chunk(c: Any, carry: Any) -> Any:
                        lo = pl.multiple_of(c * 128, 128)
                        scr["qu_pv"][:, pl.ds(lo, 128)] = ua.physical_ids(
                            src[:, pl.ds(lo, 128)], tab, per_page, self.dcp
                        )
                        return carry

                    if self.union_split:  # only the chunks of this rank's tiles
                        S = self.union_split
                        t0, nt = ua.split_tiles(n_u, jax.lax.rem(ctx.me, S), S)
                        c_lo = t0 * ua.GROUPS_PER_TILE // 128
                        c_hi = jnp.minimum(
                            ((t0 + nt) * ua.GROUPS_PER_TILE + 127) // 128,
                            (n_u + 127) // 128,
                        )
                        jax.lax.fori_loop(c_lo, c_hi, chunk, 0)
                    else:
                        jax.lax.fori_loop(0, (n_u + 127) // 128, chunk, 0)
                    src = scr["qu_pv"]
                cs = [
                    pltpu.make_async_copy(
                        src,
                        scr["qu_row"].at[pl.ds(0, 1), pl.ds(0, KU)],
                        scr["qu_sem"].at[0],
                    ),
                    pltpu.make_async_copy(
                        scr["qi_z"],
                        scr["qu_row"].at[pl.ds(0, 1), pl.ds(KU, 128)],
                        scr["qu_sem"].at[1],
                    ),
                ]
                for c in cs:
                    c.start()
                for c in cs:
                    c.wait()
            rs = [q * T + t for t in range(T)]
            ok = [self._recent_ok(ctx, r, srow) for r in rs]
            ok_any = self._recent_ok(ctx, rs[0], scol)
            for r in rs[1:]:
                ok_any = ok_any | self._recent_ok(ctx, r, scol)
            if self.dcp > 1:  # both pair ranks' heads, this rank's first
                qs = [
                    jnp.concatenate([scr["qf_q"][r], scr["qd_q"][r]], axis=0)
                    if self.dcp == 2
                    else self._group_q(ctx, r)
                    for r in rs
                ]
            elif self.union_split:  # every group rank's heads, this rank's first
                qs = [
                    jnp.concatenate(
                        [scr["qf_q"][r]]
                        + [scr["qs_q"][j, r] for j in range(self.union_split - 1)],
                        axis=0,
                    )
                    for r in rs
                ]
            else:
                qs = [scr["qf_q"][r] for r in rs]
            split_kw = (
                {"split": (jax.lax.rem(ctx.me, self.union_split), self.union_split)}
                if self.union_split
                else {}
            )
            with sc("qsa_u_attend", 2):
                res = ua.attend_request(
                    T=T,
                    nh=nh * (self.union_split or self.dcp),
                    pool=ctx.extra[POOL],
                    ring=scr["qf_ring"],
                    sems=scr["qf_ring_sem"],
                    ids=scr["qu_row"],
                    codes=scr["qu_cd"].at[q, :, pl.ds(uoff, KU)],
                    n_union=n_u,
                    table=self.tables(ctx)[1],
                    table_row=self.tab_base(ctx, l) + q,
                    qs=qs,
                    gates=[scr["qf_g"][r] for r in rs],
                    has=[scr["qi_kvl"][r] > 0 for r in rs],
                    off=self.offset(ctx, l),
                    scale_k=ctx.extra[SCALES][0],
                    scale_v=ctx.extra[SCALES][1],
                    sm_scale=g.HD**-0.5,
                    interpret=ex.interpret,
                    recent=(scr["qc_rk"][q], scr["qc_rv"][q], ok, ok_any),
                    phys=self.union_phys,
                    dcp=self.dcp,
                    sc=ctx.stream.sc,
                    **split_kw,
                )
            if self.union_split:
                self._split_stage(rs, res, nh, scr)
                return outs
            if self.dcp > 1:
                for r, (att, lse) in zip(rs, res) if self.dcp == 2 else ():
                    lse = jnp.broadcast_to(lse, (2 * nh, 128))
                    scr["qd_o"][r], scr["qd_os"][r] = att[:nh], att[nh:]
                    scr["qd_l"][r], scr["qd_ls"][r] = lse[:nh], lse[nh:]
                return outs if self.dcp == 2 else self._group_stage(ctx, rs, res, outs)
            if self.union_stats:
                assert nreq <= UNION_STATS_REQS, (nreq, UNION_STATS_REQS)
                kept = [scr["qi_kvl"][r] // 4 for r in rs]
                lane = jax.lax.broadcasted_iota(I32, (1, 128), 1)
                vals = [n_u, sum(kept[1:], kept[0]), kept[0], (kept[0] > 0).astype(I32)]
                for k in kept[1:]:
                    vals[2] = jnp.maximum(vals[2], k)
                    vals[3] = vals[3] + (k > 0).astype(I32)
                st = jnp.zeros((1, 128), I32)
                for i, v in enumerate(vals):
                    st = jnp.where(lane == i, v, st)
                scr["qu_st"][...] = st
                cp = pltpu.make_async_copy(
                    scr["qu_st"],
                    ctx.O[UNION_STATS].at[ctx.stream.sp.module_ord(l, self.name), q],
                    scr["qu_sem"].at[2],
                )
                cp.start()
                cp.wait()
            outs = list(outs)
            for t, r in enumerate(rs):
                for h in range(nh):
                    outs[h] = jnp.where(rows == r, res[t][h : h + 1], outs[h])
            return tuple(outs)

        n_act = self._active_nreq(ex)
        if self.small_batch and n_act == 1 and not self.skip_idle:
            return list(req(0, zeros))
        if self.skip_idle:  # idle request slots keep their zero rows
            n_act = jnp.minimum(self._n_live(ctx), n_act)
        return list(jax.lax.fori_loop(0, n_act, req, zeros))

    def _split_stage(self, rs: list, res: list, nh: int, scr: Any) -> None:
        """`union_split`: one request's partials, group rank `j`'s heads being rows
        `[j * nh, (j + 1) * nh)` of `att` / `lse`: this rank's into `qs_o` / `qs_l`,
        peer `me ^ j`'s into `qs_os[j - 1]` / `qs_ls[j - 1]` (head h: lse lane h)."""
        S = self.union_split
        lane = jax.lax.broadcasted_iota(I32, (1, 128), 1)
        for r, (att, lse) in zip(rs, res):
            lse = jnp.broadcast_to(lse, (S * nh, 128))
            rr = pl.ds(r, 1)
            for j in range(S):
                lrow = jnp.zeros((1, 128), F32)
                for h in range(nh):
                    lrow = jnp.where(lane == h, lse[j * nh + h : j * nh + h + 1], lrow)
                if j == 0:
                    for h in range(nh):
                        scr["qs_o"][h, rr] = att[h : h + 1]
                    scr["qs_l"][rr] = lrow
                    continue
                for h in range(nh):
                    scr["qs_os"][j - 1, h, rr] = att[j * nh + h : j * nh + h + 1]
                scr["qs_ls"][j - 1, rr] = lrow

    def _n_live(self, ctx: Any) -> Any:
        """`skip_idle`: requests up to the last one with a context (live requests come
        first; an idle request slot has context 0)."""
        n = jnp.int32(0)
        for q in range(ctx.ex.MB // ctx.ex.T):
            n = jnp.where(ctx.extra[CTXQ][q] > 0, q + 1, n)
        return n

    def _thr_tiers(self, S: int, RS: int) -> tuple:
        """Static score-row tiers of VLLM_TPU_MK_QSA_THR_FAST "h" / "c" / "r": S/2,
        3S/4, S (S/2, S with "2"), each a whole number of score chunks (`RS` rows) and
        of 128-row prefix chunks when S is."""

        def ok(x: int) -> bool:
            return x % RS == 0 and (x % 128 == 0 or S % 128 != 0)

        lows = (S // 2,) if self.tier_two else (S // 2, 3 * S // 4)
        return tuple(x for x in lows if x and ok(x)) + (S,)

    def _by_tier(self, nv: Any, tiers: tuple, fn: Any) -> Any:
        """`fn(Sx)` for the smallest tier `Sx` with `Sx * 128 >= nv` (scalar visible
        groups): one static scan per tier, chosen by nested conds."""
        if len(tiers) == 1:
            return fn(tiers[0])
        return jax.lax.cond(
            nv <= tiers[0] * 128,
            lambda: fn(tiers[0]),
            lambda: self._by_tier(nv, tiers[1:], fn),
        )

    def _combine_rows(self, ctx: Any) -> Any:
        """Rows `_dcp_combine` merges: every active row, or under `skip_idle` the live
        requests' rows (an idle request's partials are never written; its rows stay 0,
        as in the union attention without DCP)."""
        n = self._active_rows(ctx.ex)
        if not self.skip_idle:
            return n
        return jnp.minimum(self._n_live(ctx) * ctx.ex.T, n)

    def _dcp_pair(self, ctx: Any, src: Any, dst: Any, i: int) -> None:
        """`src` -> the pair rank's `dst` (and its `src` -> ours), waited on both
        sides."""
        scr = ctx.scr
        ctx.comm.exchange(
            ctx.comm.group_copies(
                lambda off: src,
                dst,
                scr[f"qd_ssem{i}"],
                scr[f"qd_rsem{i}"],
                2,
            )
        )

    def _dcp_attend(self, ctx: Any, l: Any, zeros: tuple) -> None:  # noqa: E741
        """Pair q exchange, then the union attention over this rank's groups for both
        ranks'
        heads (partials into `qd_o` / `qd_l` and, for the pair rank, `qd_os` / `qd_ls`).
        """
        scr, sc = ctx.scr, ctx.stream.sc
        with sc("qsa_dcp_qx", 2):
            self._dcp_pair(ctx, scr["qf_q"], scr["qd_q"], 0)
        self._attend_unions(ctx, l, zeros)
        with sc("qsa_dcp_px", 2):
            self._dcp_pair(ctx, scr["qd_os"], scr["qd_or"], 1)
            self._dcp_pair(ctx, scr["qd_ls"], scr["qd_lr"], 2)

    def _dcp_combine(self, ctx: Any) -> list[jax.Array]:
        """This rank's heads: the pair's partials merged by LSE, then gated
        (`dcp_combine`'s
        math and rounding; rows no rank owns a token of stay 0). `nh` `[MB, HD]` F32."""
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        nh = self.nh(g, ex)
        rows = jax.lax.broadcasted_iota(I32, (ex.MB, 1), 0)

        def row(r: Any, outs: Any) -> Any:
            l0, l1 = scr["qd_l"][r][:, 0:1], scr["qd_lr"][r][:, 0:1]
            top = jnp.maximum(l0, l1)
            fin = top > -jnp.inf
            safe = jnp.where(fin, top, 0.0)
            w0 = jnp.where(fin, jnp.exp(l0 - safe), 0.0)
            w1 = jnp.where(fin, jnp.exp(l1 - safe), 0.0)
            tot = w0 + w1
            o = (w0 * scr["qd_o"][r] + w1 * scr["qd_or"][r]) / jnp.where(
                tot > 0, tot, 1.0
            )
            gated = (
                (
                    o.astype(BF16).astype(F32)
                    * jax.nn.sigmoid(scr["qf_g"][r].astype(F32))
                    .astype(BF16)
                    .astype(F32)
                )
                .astype(BF16)
                .astype(F32)
            )
            res = jnp.where(fin, gated, 0.0)
            return tuple(
                jnp.where(rows == r, res[h : h + 1], o_) for h, o_ in enumerate(outs)
            )

        zeros = tuple(jnp.zeros((ex.MB, g.HD), F32) for _ in range(nh))
        return list(jax.lax.fori_loop(0, self._combine_rows(ctx), row, zeros))

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        ex, scr, g = ctx.ex, ctx.scr, ctx.g
        nh, T = self.nh(g, ex), ex.T
        sc = ctx.stream.sc
        with sc("qsa_proj"):
            kv = self._project(ctx, l, slot)
        qx: list = []
        if self.union_split:  # the group's q, in flight under the selection
            qx = self._split_group(ctx, lambda j: scr["qf_q"], scr["qs_q"], 0)
            for d in qx:
                d.start()
        with sc("qsa_select"):
            self._select(ctx, l, slot)
        rows = jax.lax.broadcasted_iota(I32, (ex.MB, 1), 0)
        srow = jax.lax.broadcasted_iota(I32, (1, 8), 1)
        scol = jax.lax.broadcasted_iota(I32, (8, 1), 0)

        def row(r: Any, carry: Any) -> Any:
            *outs, g0, pre = carry
            q = r // T
            c0 = ctx.extra[CTXQ][q]
            ga = c0 // 4
            p_r = c0 + r - q * T
            n_r, tail = ctx.extra[NVIS][r], ctx.extra[TAIL][r]
            live = r < ex.B

            def ok(s: Any) -> Any:
                pos = 4 * ga + s
                grp = pos // 4
                part = (grp == n_r) & (tail > 0)
                full = (grp == ga) & (ga < n_r) & (scr["qc_sga"][r] > 0)
                return live & (pos <= p_r) & (part | full)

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
                rows_per_req=T,
                table_row_base=self.tab_base(ctx, l),
                q=scr["qf_q"][r],
                gate=scr["qf_g"][r],
                off=self.offset(ctx, l),
                scale_k=ctx.extra[SCALES][0],
                scale_v=ctx.extra[SCALES][1],
                sm_scale=g.HD**-0.5,
                interpret=ex.interpret,
                recent=(scr["qc_rk"][q], scr["qc_rv"][q], ok(srow), ok(scol)),
            )
            return (
                *(jnp.where(rows == r, out[h : h + 1], o) for h, o in enumerate(outs)),
                g0,
                pre,
            )

        zeros = tuple(jnp.zeros((ex.MB, g.HD), F32) for _ in range(nh))
        with sc("qsa_attend"):
            if self.union_split:
                self._split_attend(ctx, l, zeros, qx)
                with sc("qsa_split_combine", 2):
                    outs = self._split_combine(ctx)
            elif self.dcp > 1:
                self._dcp_attend(ctx, l, zeros)
                with sc("qsa_dcp_combine", 2):
                    outs = self._dcp_combine(ctx)
            elif self.union_attn:
                outs = self._attend_unions(ctx, l, zeros)
            else:
                *outs, _, _ = jax.lax.fori_loop(
                    0, ex.MB, row, (*zeros, jnp.int32(0), jnp.int32(0))
                )
        with sc("qsa_store"):
            for h, o in enumerate(outs):
                scr["xb2"][:, pl.ds(h * g.HD, g.HD)] = o.astype(BF16)
            kv.wait()
        with ctx.stream.segment(lazy=False):
            return ctx.stream.dmatmul("o_proj", scr["xb2"], g.H)


# ------------------------------------------- main-KV DCP over a group of 4 (q38 L1-D14)
class QSAFullStepGroupBlock(QSAFullStepBlock):
    """`QSAFullStepBlock` at main-KV DCP 4 (q38 L1-D14, D14): MM's pair path (dongruizi
    d640fddff: peer `me ^ 1`)
    generalized to the stock DCP group of D = 4. TP ranks [4k, 4k + 4) share one KV head
    (qsa.py
    `main_kv_dcp_group`; `kv_rank = tp_rank // 4` at TP 8 with 2 KV heads), DCP rank `dr
    = me % D` (stock
    `dcp_rank`, the cache writer's owner rule), peers `me ^ off` for off = 1 .. D-1
    (inside the group). The
    exchange and the merge follow PD's W DCP path (blocks/qsa_attn/dcp.py
    `dcp_attend_requests` /
    `merge_heads`, q38 D-MK SA-4 / SA-6 on 80b612e33; ported with credit): every rank
    attends the group's
    D * nh heads over the groups it owns, the partial for each peer's heads goes back to
    that peer, and each
    rank merges its own heads' D partials by LSE in DCP-rank order (stock
    `qsa_rpa.dcp_combine`'s math and
    gate rounding). Slots are XOR offsets, so every copy's source and destination slot
    is static on both
    sides: rank `me ^ off` lands in slot `off - 1` of `qdg_q` and slot `off` of `qdg_or`
    / `qdg_lr` (slot 0
    = this rank's own partial).

    A subclass, selected by `wholestep_spec` when dcp > 2, so that no line the DCP-1 /
    DCP-2 programs trace
    changes: `_dcp_scratch` / `_dcp_attend` / `_dcp_combine` are overridden under MM's
    names, and the three
    in-place `self.dcp == 2` dispatches in `_attend_unions` keep MM's call spans.
    Compressed-key DCP stays
    pair-only (refused here)."""

    def __init__(
        self, *, dcp: int = 4, compressed_dcp: bool = False, **kw: Any
    ) -> None:
        assert dcp == 4, dcp
        assert not compressed_dcp, (
            "compressed-key DCP is main-KV DCP 2 only (pair ranks)"
        )
        super().__init__(
            dcp=2, **kw
        )  # MM's checks under the pair's rules (union attention required)
        self.dcp = dcp

    def _dcp_scratch(self, g: Any, ex: ExecSpec) -> list[ScratchReq]:
        """Main-KV DCP over a group of D > 2: the peers' q (`qdg_q [D - 1, MB, nh, HD]`,
        slot
        `off - 1` = rank `me ^ off`), this rank's partials over the peers' heads
        (`qdg_os` / `qdg_ls`,
        slot `off - 1` goes to rank `me ^ off`) and every partial over this rank's heads
        (`qdg_or` /
        `qdg_lr [D, ...]`, slot 0 = own, slot `off` = from rank `me ^ off`); lse rows
        lane-broadcast
        `[nh, 128]`."""
        nh, D = self.nh(g, ex), self.dcp
        assert D & (D - 1) == 0 and ex.R % D == 0, (
            D,
            ex.R,
        )  # aligned XOR groups of the TP mesh
        o = lambda n: pltpu.VMEM((n, ex.MB, nh, g.HD), F32)  # noqa: E731
        lse = lambda n: pltpu.VMEM((n, ex.MB, nh, 128), F32)  # noqa: E731
        return [
            ScratchReq("qdg_q", o(D - 1)),
            ScratchReq("qdg_os", o(D - 1)),
            ScratchReq("qdg_ls", lse(D - 1)),
            ScratchReq("qdg_or", o(D)),
            ScratchReq("qdg_lr", lse(D)),
        ] + [
            ScratchReq(f"qdg_{k}sem{i}", pltpu.SemaphoreType.DMA((D - 1,)))
            for i in range(3)
            for k in "sr"
        ]

    def _group_q(self, ctx: Any, r: Any) -> jax.Array:
        """Row `r`'s queries for the group's D * nh heads: this rank's, then rank `me ^
        off`'s for
        off = 1 .. D-1 (the order `_group_stage` splits the partials in)."""
        scr = ctx.scr
        return jnp.concatenate(
            [scr["qf_q"][r]] + [scr["qdg_q"][j, r] for j in range(self.dcp - 1)], axis=0
        )

    def _group_stage(self, ctx: Any, rs: list, res: list, outs: Any) -> Any:
        """One request's partials: this rank's heads into `qdg_or[0]` / `qdg_lr[0]`,
        rank
        `me ^ off`'s into `qdg_os[off - 1]` / `qdg_ls[off - 1]` (sent by `_dcp_attend`).
        """
        scr, D = ctx.scr, self.dcp
        nh = self.nh(ctx.g, ctx.ex)
        for r, (att, lse) in zip(rs, res):
            lse = jnp.broadcast_to(lse, (D * nh, 128))
            scr["qdg_or"][0, r], scr["qdg_lr"][0, r] = att[:nh], lse[:nh]
            for off in range(1, D):
                h = slice(off * nh, (off + 1) * nh)
                scr["qdg_os"][off - 1, r], scr["qdg_ls"][off - 1, r] = att[h], lse[h]
        return outs

    def _group_copies(self, ctx: Any, src: Any, dst: Any, i: int) -> list[Any]:
        """`src(off)` -> rank `me ^ off`'s `dst(off)` for every peer, semaphores
        `qdg_[sr]sem{i}`
        slot `off - 1` (the peer's copy to this rank uses the same offset: XOR is
        symmetric)."""
        scr = ctx.scr
        return [
            pltpu.make_async_remote_copy(
                src_ref=src(off),
                dst_ref=dst(off),
                send_sem=scr[f"qdg_ssem{i}"].at[off - 1],
                recv_sem=scr[f"qdg_rsem{i}"].at[off - 1],
                device_id=(ctx.me ^ off,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for off in range(1, self.dcp)
        ]

    def _dcp_attend(self, ctx: Any, l: Any, zeros: tuple) -> None:  # noqa: E741  # noqa: E741
        """MM's `_dcp_attend` for a group of D: q all-gather, the union attention over
        this rank's groups
        for the group's D * nh heads, then every peer's partials back to it."""
        scr, sc = ctx.scr, ctx.stream.sc
        with sc("qsa_dcp_qx", 2):
            ctx.comm.exchange(
                self._group_copies(
                    ctx,
                    lambda off: scr["qf_q"],
                    lambda off: scr["qdg_q"].at[off - 1],
                    0,
                )
            )
        self._attend_unions(ctx, l, zeros)
        with sc("qsa_dcp_px", 2):
            ctx.comm.exchange(
                self._group_copies(
                    ctx,
                    lambda off: scr["qdg_os"].at[off - 1],
                    lambda off: scr["qdg_or"].at[off],
                    1,
                )
                + self._group_copies(
                    ctx,
                    lambda off: scr["qdg_ls"].at[off - 1],
                    lambda off: scr["qdg_lr"].at[off],
                    2,
                )
            )

    def _dcp_combine(self, ctx: Any) -> list[jax.Array]:
        """MM's `_dcp_combine` for a group of D. This rank's heads: the group's D
        partials merged by LSE in DCP-rank order (rank `k`'s is
        slot `k ^ dr`), then gated: PD's `merge_heads` = stock `dcp_combine`'s math and
        rounding (rows
        no rank owns a token of stay 0). `nh` `[MB, HD]` F32."""
        ex, scr, g, D = ctx.ex, ctx.scr, ctx.g, self.dcp
        nh = self.nh(g, ex)
        rows = jax.lax.broadcasted_iota(I32, (ex.MB, 1), 0)
        dr = jax.lax.rem(ctx.me, D)

        def row(r: Any, outs: Any) -> Any:
            os_ = [scr["qdg_or"][k ^ dr, r] for k in range(D)]
            ls = [scr["qdg_lr"][k ^ dr, r][:, 0:1] for k in range(D)]
            top = ls[0]
            for x in ls[1:]:
                top = jnp.maximum(top, x)
            fin = top > -jnp.inf
            safe = jnp.where(fin, top, 0.0)
            tot = acc = None
            for o_k, l_k in zip(os_, ls):
                w = jnp.where(fin, jnp.exp(l_k - safe), 0.0)
                tot = w if tot is None else tot + w
                acc = w * o_k if acc is None else acc + w * o_k
            o = acc / jnp.where(tot > 0, tot, 1.0)
            gated = (
                (
                    o.astype(BF16).astype(F32)
                    * jax.nn.sigmoid(scr["qf_g"][r].astype(F32))
                    .astype(BF16)
                    .astype(F32)
                )
                .astype(BF16)
                .astype(F32)
            )
            res = jnp.where(fin, gated, 0.0)
            return tuple(
                jnp.where(rows == r, res[h : h + 1], o_) for h, o_ in enumerate(outs)
            )

        zeros = tuple(jnp.zeros((ex.MB, g.HD), F32) for _ in range(nh))
        return list(jax.lax.fori_loop(0, self._combine_rows(ctx), row, zeros))
