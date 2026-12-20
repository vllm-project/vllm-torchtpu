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
"""Qwen3.8 GDN block that reads its states from the qwen4_exp unified pool.

The base `GDNBlock` takes per-layer `conv` / `rec` state arrays. Here the
kernel reads them itself from the model's pool (extra input `gdn_pool`, one
per-rank pool `[blocks * split, kb, 1, 4, 256]` FP8 bytes, `kb * split = 512`):
manager block `m` holds the f32 recurrent state `[vh, KD, VD]` in its rows
`0 .. 383` and the f32 conv history `[3, QKV]` in rows `384 .. 399`, whatever
the kernel block size `kb` (128 or 512 in served configs).
`gdn_rb` (SMEM) names each request's read block and `gdn_hi` whether it has a
prior state (0 = start from zero); like `gdn_wb` below they are flat `[rows * NS]`
tables, GDN layer `o`'s row `ids_row0 + o` (`Qwen38PoolGDN.ids_rows`: several calls
can share one table). Bytes are reinterpreted
with the same typed view as the model's own GDN kernel (`ref.bitcast` to f32,
row-major). Checkpoints are returned as `conv_ckpt` / `rec_ckpt`, or with
`ckpt_write` on the whole-state verify path written into the pool by the kernel.

Checkpoint writes (`ckpt_write`, VLLM_TPU_MK_GDN_CKPT_WRITE; verify buckets up to
`wide_rows`): each verify row's checkpoint goes straight from `recb` / `convb` to
its write block `gdn_wb [rows * NS * T]` (0 = not written), the bytes
`qwen38_scatter.scatter_gdn_ckpts_fast` writes from the kernel's outputs: the
state widened to f32 in the pool's typed view (rows 0 .. 383), then the conv
window (rows `t + 1 .. t + 3` of the history, zero-padded to `CONV_ROWS`). Each
checkpoint is staged in request staging buffer `i % bufs` and written by DMA
straight into the pool input (`ExtraInput.written`); the layer's last copies are
waited before the next GDN layer reuses the staging buffers, so they overlap the
MoE sublayer.

With an f32 recurrent state (`VLLM_TPU_MK_GDN_REC_F32=1`) on the whole-state path
the gather writes each request's state straight into the block's `recb` instead
of through `pg_rec`: an f32 `pg_rec` (NS * 384 KiB) does not fit beside the f32
`recb` at b32.

Chunk gather (`VLLM_TPU_MK_GDN_CHUNK_GATHER`, auto above 32 rows): on the chunked
(`GCH`) verify path each row chunk's states are read from the pool when the chunk's
`recb` slot is filled, through per-slot FP8 staging, instead of from a `pg_rec`
holding every request's state (NS * 384 KiB f32: 12 MiB at 128 rows). Same values
(typed f32 view, zero without a prior state, cast to `REC`); scheduling only.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any

import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..blocks.gdn.params import GDNParams
from ..exec_spec import ExecSpec
from ..ops import F32, I32, REC, rup
from ..pool.config import cache_exec
from ..spec import ExtraInput, StateDecl
from .qwen38 import Qwen38GDN

POOL = "gdn_pool"
READ_BLOCKS = "gdn_rb"
WRITE_BLOCKS = "gdn_wb"
HAS_STATE = "gdn_hi"
MANAGER_ROWS = 512  # pool rows (tokens) per manager block
SSM_ROWS = 128  # pool rows per staged recurrent-state chunk
SSM_BLOCKS = 3  # chunks holding the recurrent state (rows 0 .. 383)
CONV_ROWS = 16  # pool rows holding the conv history (rounded to a power of two)


# "auto": chunk gather on chunked verify buckets above 32 rows; "1": every chunked
# verify bucket; "0": off (states staged in `pg_rec`).
CHUNK_GATHER = os.environ.get("VLLM_TPU_MK_GDN_CHUNK_GATHER", "auto")
CHUNK_GATHER_AUTO_ROWS = 32
# Staging buffers with `Qwen38PoolGDN.state_prefetch`: up to this many requests' copies go
# out before the HC mix (whole-state gather), and up to `CONV_PREFETCH_BUFS` requests' conv
# histories (16 KiB each) under the chunk gather.
PREFETCH_BUFS = 8
CONV_PREFETCH_BUFS = 16


def _chunk_gather(gp: GDNParams, ex: ExecSpec) -> bool:
    """Read each `GCH` row chunk's states from the pool into its `recb` slot."""
    if CHUNK_GATHER == "0" or not (gp.GCH and ex.VER) or gp.GPR or cache_exec(ex).FUSED:
        return False
    return CHUNK_GATHER == "1" or ex.B > CHUNK_GATHER_AUTO_ROWS


def _gather_into_recb(gp: GDNParams, ex: ExecSpec) -> bool:
    """Gather pool states straight into `recb` (f32 state, whole-state path)."""
    return REC == F32 and not gp.GCH and not cache_exec(ex).FUSED


def table_id(ctx: Any, name: str, row: Any, i: Any) -> Any:
    """Entry `i` of row `row` of the flat block-id table `name` (`NS` entries per row,
    `NS * T` for the write blocks)."""
    width = ctx.ex.NS * (ctx.ex.T if name == WRITE_BLOCKS else 1)
    return ctx.extra[name][row * width + i]


def pool_rows(pool: Any, m: Any, row: int, n: int) -> Any:
    """Rows `[row, row + n)` of manager block `m` of a `[blocks, kb, ...]` pool ref."""
    kb = pool.shape[1]
    assert MANAGER_ROWS % kb == 0 and row % kb + n <= kb, (kb, row, n)
    return pool.at[m * (MANAGER_ROWS // kb) + row // kb, pl.ds(row % kb, n)]


class _LayerView:
    """Stands in for a per-layer state array: `.at[o, *rest]` -> `ref.at[*rest]`."""

    def __init__(self, ref: Any) -> None:
        self.ref = ref
        self.at = self

    def __getitem__(self, idx: Any) -> Any:
        rest = idx[1:] if isinstance(idx, tuple) else ()
        return self.ref.at[rest] if rest else self.ref


def _typed_f32(block_ref: Any, interpret: bool, lanes: int) -> Any:
    """Whole `[rows, 1, 4, 256]` FP8 scratch ref -> f32 values `(-1, lanes)`, row-major.

    4 consecutive pack rows form one 32-bit word per lane. On TPU this is the
    ref bitcast + lane split the model's GDN kernel uses
    (`kernels/typed_ldst.py`); the Pallas TPU interpreter has no ref bitcast,
    so interpret mode bitcasts the loaded bytes, which groups the same rows.
    """
    if interpret:
        raw = block_ref[...]
        words = pltpu.bitcast(raw.reshape(-1, raw.shape[-1]), jnp.float32)
        return words.reshape(-1, lanes)
    view = block_ref.bitcast(jnp.float32)
    return view.reshape(-1, lanes)[...]


def store_typed_f32(ref: Any, vals: Any, interpret: bool) -> None:
    """f32 `vals` (row-major, 128 or 256 lanes) -> whole FP8 byte ref
    `[rows, 1, 4, 256]`: the inverse of `_typed_f32`."""
    if interpret:
        words = vals.reshape(-1, ref.shape[-1])
        ref[...] = pltpu.bitcast(words, ref.dtype).reshape(ref.shape)
        return
    view = ref.bitcast(jnp.float32)
    view.reshape(-1, vals.shape[-1])[...] = vals


def _pool_state(raws: list[Any], interp: bool, vh: int, KD: int, VD: int) -> Any:
    """A request's f32 recurrent state `[vh, KD, VD]` from its staged FP8 pool rows."""
    # 128-lane rows: the state's row-major order, so only the leading
    # dimension is split (lane-changing reshapes do not lower).
    return jnp.concatenate([_typed_f32(r, interp, VD) for r in raws], axis=0)[
        : vh * KD
    ].reshape(vh, KD, VD)


class _ChunkIn:
    """`rec_chunk` read handle of the chunk gather: row chunk `j`'s requests' pool
    states -> the tail of `recb` slot `s` (where the stock chunk read puts them).

    `start` issues the requests' FP8 pool-row copies into slot `s`'s staging;
    `wait` waits for them and writes the f32 states (zero without a prior state)
    as `REC`. The caller orders both after slot `s`'s previous write-back. `row`: the
    layer's row of the block-id tables."""

    def __init__(
        self, ctx: Any, gp: GDNParams, row: Any, j: Any, s: Any, n: int
    ) -> None:
        T = ctx.ex.T
        self.ctx, self.gp, self.row, self.s, self.n = ctx, gp, row, s, n
        self.nseq = n // (T * gp.vh)
        per = gp.CB // T
        r0 = j * per if isinstance(j, int) else pl.multiple_of(j * per, per)
        self.seqs = [r0 + q for q in range(self.nseq)]

    def _slots(self, body: Any) -> None:
        """`body(sv)` for the static slot `sv == s` (staging refs are whole refs)."""
        if isinstance(self.s, int):
            body(self.s)
            return
        for sv in range(self.gp.NRB):

            @pl.when(self.s == sv)
            def _(sv=sv):
                body(sv)

    def _copies(self, sv: int) -> list[Any]:
        ctx = self.ctx
        pool, scr = ctx.extra[POOL], ctx.scr
        cps = []
        for q, sq in enumerate(self.seqs):
            m = table_id(ctx, READ_BLOCKS, self.row, sq)
            for j in range(SSM_BLOCKS):
                cps.append(
                    pltpu.make_async_copy(
                        pool_rows(pool, m, j * SSM_ROWS, SSM_ROWS),
                        scr[f"pg_cs{sv}{q}{j}"],
                        scr["pg_csem"].at[sv, q, j],
                    )
                )
        return cps

    def start(self) -> None:
        def body(sv: int) -> None:
            for c in self._copies(sv):
                c.start()

        self._slots(body)

    def wait(self) -> None:
        ctx, gp = self.ctx, self.gp
        scr, vh = ctx.scr, gp.vh
        interp = bool(ctx.ex.interpret)
        ni = self.n // ctx.ex.T

        def body(sv: int) -> None:
            for c in self._copies(sv):
                c.wait()
            for q, sq in enumerate(self.seqs):
                keep = table_id(ctx, HAS_STATE, self.row, sq) != 0
                state = _pool_state(
                    [scr[f"pg_cs{sv}{q}{j}"] for j in range(SSM_BLOCKS)],
                    interp,
                    vh,
                    gp.KD,
                    gp.VD,
                )
                r = self.n - ni + q * vh
                scr["recb"][sv, r : r + vh] = jnp.where(keep, state, 0.0).astype(REC)

        self._slots(body)


class _ChunkOut:
    """`rec_chunk` write handle for in-kernel `GCH` verify checkpoint writes.

    Stages chunk `j`'s `n // vh` verify checkpoints (`recb` slot `s` + `convb`) into
    `pg_raw0..` / `pg_craw0..` after waiting for chunk `j - 1`'s `CB` writes to land,
    then starts async DMAs straight to `gdn_pool`. Because `recb` slot `s` is copied into
    staging synchronously inside `start()`, `wait()` is a no-op and chunk `NCH - 1`'s
    writes remain in flight across the following sublayers until `_drain_writes`.
    """

    def __init__(
        self,
        block: Qwen38PoolGDN,
        ctx: Any,
        gp: GDNParams,
        o: Any,
        row: Any,
        j: Any,
        s: Any,
        n: int,
    ) -> None:
        T = ctx.ex.T
        self.block, self.ctx, self.gp = block, ctx, gp
        self.o, self.row, self.j, self.s, self.n = o, row, j, s, n
        self.n_rows = n // gp.vh
        self.nseq = self.n_rows // T
        per = gp.CB // T
        self.r0_seq = j * per if isinstance(j, int) else pl.multiple_of(j * per, per)
        self.r0_row = (
            j * gp.CB if isinstance(j, int) else pl.multiple_of(j * gp.CB, gp.CB)
        )

    def start(self) -> None:
        ctx, gp = self.ctx, self.gp
        ex, scr = ctx.ex, ctx.scr
        T, vh, KD, VD, QKV = ex.T, gp.vh, gp.KD, gp.VD, gp.QKV
        interp = bool(ex.interpret)
        hb = vh // SSM_BLOCKS
        assert hb * SSM_BLOCKS == vh and hb * KD * VD == SSM_ROWS * 256, (vh, KD, VD)
        per = QKV // 256
        assert per * 256 == QKV and 3 * per <= CONV_ROWS, QKV

        if isinstance(self.j, int):
            if self.j > 0:
                r_prev = (self.j - 1) * gp.CB
                for k in range(gp.CB):
                    self.block._wait_write_slot(ctx, self.o, r_prev + k, k)
        else:

            @pl.when(self.j > 0)
            def _():
                r_prev = (self.j - 1) * gp.CB
                for k in range(gp.CB):
                    self.block._wait_write_slot(ctx, self.o, r_prev + k, k)

        st = scr["recb"].at[self.s]
        for k in range(self.n_rows):
            for b_ssm in range(SSM_BLOCKS):
                h0 = k * vh + b_ssm * hb
                vals = st[h0 : h0 + hb].astype(F32).reshape(hb * KD, VD)
                store_typed_f32(scr[f"pg_raw{k}{b_ssm}"], vals, interp)

        pad = jnp.zeros((CONV_ROWS - 3 * per, 256), F32)
        for q in range(self.nseq):
            cv_req = scr["convb"][self.r0_seq + q]
            for t in range(T):
                k = q * T + t
                cv = cv_req[t + 1 : t + 4]
                win = [
                    cv[r : r + 1, c * 256 : (c + 1) * 256]
                    for r in range(3)
                    for c in range(per)
                ]
                crow = jnp.concatenate(win + [pad], axis=0)
                store_typed_f32(scr[f"pg_craw{k}"], crow, interp)

        for k in range(self.n_rows):
            m = table_id(ctx, WRITE_BLOCKS, self.row, self.r0_row + k)

            @pl.when(m != 0)
            def _(m=m, k=k):
                for c in self.block._write_copies(ctx, m, k):
                    c.start()

    def wait(self) -> None:
        return


class Qwen38PoolGDN(Qwen38GDN):
    """`Qwen38GDN` whose input states come straight from the unified pool.

    `state_prefetch` (VLLM_TPU_MK_GDN_STATE_PREFETCH; the block under an `HCSublayer`,
    which calls `prefetch`): the gather's first requests' pool copies (the chunk gather: their
    conv histories only), one per staging buffer, start before the layer's HC mix instead of
    in `gdn_pool_gather`.

    `ckpt_write`: the verify checkpoints are written into the pool in-kernel where
    `writes_ckpts` holds (module docstring); no `conv_ckpt` / `rec_ckpt` outputs.

    `ids_rows` = `(row0, rows)`: the block-id tables hold `rows` GDN layers and this
    kernel's layer `o` is row `row0 + o` (default: its own `NGDN` rows)."""

    ckpt_write = False
    ids_rows: tuple[int, int] | None = None

    def __init__(
        self,
        *,
        state_prefetch: bool = False,
        ckpt_write: bool = False,
        ids_rows: tuple[int, int] | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(**kw)
        self.state_prefetch = bool(state_prefetch)
        self.ckpt_write = bool(ckpt_write)
        self.ids_rows = ids_rows

    def _row(self, o: Any) -> Any:
        """GDN layer `o`'s row of the block-id tables."""
        return o if self.ids_rows is None else self.ids_rows[0] + o

    def writes_ckpts(self, ex: ExecSpec) -> bool:
        """In-kernel checkpoint writes: whole-state and chunked (`GCH`) verify."""
        if not (self.ckpt_write and ex.VER):
            return False
        ce = cache_exec(ex)
        return not (ce.GPR or ce.FUSED)

    def overlaps_ckpts(self, ex: ExecSpec) -> bool:
        """Whole-state checkpoint writes run in the all-reduce's wait (`during_reduce`);
        chunked (`GCH`) writes overlap per chunk inside `gdn_rec_chunked`."""
        return self.writes_ckpts(ex) and not ex.WIDE and self.tunables(ex).ckpt_overlap

    def states(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        return []

    def outputs(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        return [] if self.writes_ckpts(ex) else super().outputs(g, ex)

    def extra_inputs(self, g: Any, ex: ExecSpec) -> list[ExtraInput]:
        row0, rows = self.ids_rows or (0, g.NGDN)
        assert row0 + g.NGDN <= rows, (self.ids_rows, g.NGDN)
        n = (rows * ex.NS,)
        writes = self.writes_ckpts(ex)
        out = [
            ExtraInput(POOL, "hbm", written=writes),
            ExtraInput(READ_BLOCKS, "smem", n, I32),
            ExtraInput(HAS_STATE, "smem", n, I32),
        ]
        if writes:
            out.append(ExtraInput(WRITE_BLOCKS, "smem", (rows * ex.NS * ex.T,), I32))
        return out

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> dict[str, Any]:
        scr = dict(super().scratch(g, ex, plan))
        lay = self.lin_in_layout(g, ex)
        f8 = jnp.float8_e4m3fn
        gp = plan.block_params[self.name]
        writes = self.writes_ckpts(ex)
        # `Tiles.lean_scratch`: the chunk gather (`ssm=False`) never stages SSM rows in
        # `pg_raw*` (6 x 128 KiB unused), unless `writes_ckpts` stages checkpoints there.
        raw = writes or not (ex.resolved_tiles.lean_scratch and _chunk_gather(gp, ex))
        # One whole ref per staged block: a typed view of a sliced ref is not
        # supported everywhere, a view of a whole scratch ref is.
        # The chunk gather stages only conv histories: its SSM staging stays at 2 buffers
        # unless `writes_ckpts` needs `CB` checkpoint staging slots.
        bufs = self._bufs(gp, ex)
        n_ckpt = (gp.CB if gp.GCH else bufs) if writes else 0
        n_raw = max(2 if _chunk_gather(gp, ex) else bufs, n_ckpt)
        n_craw = max(bufs, n_ckpt)
        for b in range(n_craw):
            for j in range(SSM_BLOCKS if raw and b < n_raw else 0):
                scr[f"pg_raw{b}{j}"] = pltpu.VMEM((SSM_ROWS, 1, 4, 256), f8)
            scr[f"pg_craw{b}"] = pltpu.VMEM((CONV_ROWS, 1, 4, 256), f8)
        scr.update(
            pg_sem=pltpu.SemaphoreType.DMA((bufs, SSM_BLOCKS + 1)),
            pg_conv=pltpu.VMEM((ex.NS, rup(3 + ex.T, 8), lay.QKV), F32),
        )
        if writes:
            assert raw and n_raw >= n_ckpt and n_craw >= n_ckpt, (
                raw,
                n_raw,
                n_craw,
                n_ckpt,
            )
            scr["pg_wsem"] = pltpu.SemaphoreType.DMA((n_ckpt, SSM_BLOCKS + 1))
        if _chunk_gather(gp, ex):
            # Per ring slot and request of a chunk: the state's FP8 pool rows.
            for sv in range(gp.NRB):
                for q in range(gp.CB // ex.T):
                    for j in range(SSM_BLOCKS):
                        scr[f"pg_cs{sv}{q}{j}"] = pltpu.VMEM((SSM_ROWS, 1, 4, 256), f8)
            scr["pg_csem"] = pltpu.SemaphoreType.DMA(
                (gp.NRB, gp.CB // ex.T, SSM_BLOCKS)
            )
        elif not _gather_into_recb(gp, ex):
            scr["pg_rec"] = pltpu.VMEM((ex.NS * lay.vh, lay.KD, lay.VD), REC)
        return scr

    def _copies(
        self, ctx: Any, o: Any, s: int, buf: int, ssm: bool = True
    ) -> list[Any]:
        pool, scr = ctx.extra[POOL], ctx.scr
        m = table_id(ctx, READ_BLOCKS, self._row(o), s)
        cps = [
            pltpu.make_async_copy(
                pool_rows(pool, m, j * SSM_ROWS, SSM_ROWS),
                scr[f"pg_raw{buf}{j}"],
                scr["pg_sem"].at[buf, j],
            )
            for j in range(SSM_BLOCKS if ssm else 0)
        ]
        cps.append(
            pltpu.make_async_copy(
                pool_rows(pool, m, SSM_BLOCKS * SSM_ROWS, CONV_ROWS),
                scr[f"pg_craw{buf}"],
                scr["pg_sem"].at[buf, SSM_BLOCKS],
            )
        )
        return cps

    def _write_copies(self, ctx: Any, m: Any, buf: int) -> list[Any]:
        """Staging buffer `buf` -> the state and conv rows of manager block `m`."""
        pool, scr = ctx.extra[POOL], ctx.scr
        srcs = [scr[f"pg_raw{buf}{j}"] for j in range(SSM_BLOCKS)]
        srcs.append(scr[f"pg_craw{buf}"])
        rows = [(j * SSM_ROWS, SSM_ROWS) for j in range(SSM_BLOCKS)]
        rows.append((SSM_BLOCKS * SSM_ROWS, CONV_ROWS))
        sem = scr["pg_wsem"]
        return [
            pltpu.make_async_copy(src, pool_rows(pool, m, r, n), sem.at[buf, j])
            for j, (src, (r, n)) in enumerate(zip(srcs, rows))
        ]

    def _wait_write_slot(self, ctx: Any, o: Any, i: Any, buf: int) -> None:
        """Wait for checkpoint `i`'s write of GDN layer `o` in staging slot `buf`."""
        m = table_id(ctx, WRITE_BLOCKS, self._row(o), i)

        @pl.when(m != 0)
        def _():
            for c in self._write_copies(ctx, m, buf):
                c.wait()

    def _wait_write(self, ctx: Any, o: Any, i: int) -> None:
        """Wait for checkpoint `i`'s write of GDN layer `o` (none to its block 0)."""
        self._wait_write_slot(ctx, o, i, i % self._ckpt_bufs(ctx.scr))

    def _drain_writes(self, ctx: Any, o: Any) -> None:
        """Wait for the previous GDN layer's writes still in flight, before layer `o`
        reuses the staging buffers (`_write_ckpts` / `_ChunkOut` waited for the earlier ones)."""
        if not self.writes_ckpts(ctx.ex) or "gdn_state" in ctx.skip:
            return
        gp = ctx.block_params(self.name)
        prev = o - 1 if isinstance(o, int) else jnp.maximum(o - 1, 0)

        @pl.when(o > 0)
        def _():
            if gp.GCH:
                n_last = gp.TR if gp.TR else gp.CB
                r0 = ctx.ex.B - n_last
                for k in range(n_last):
                    self._wait_write_slot(ctx, prev, r0 + k, k)
            else:
                n, nb = ctx.ex.NS * ctx.ex.T, self._ckpt_bufs(ctx.scr)
                for i in range(max(0, n - nb), n):
                    self._wait_write_slot(ctx, prev, i, i % nb)

    def _write_ckpts(self, ctx: Any, gp: GDNParams, o: Any) -> None:
        """Layer `o`'s verify checkpoints (`recb` / `convb`) -> their pool blocks,
        through the staging buffers (checkpoint `i` in `i % bufs`): the bytes of
        `scatter_gdn_ckpts_fast`."""
        ex, scr = ctx.ex, ctx.scr
        T, vh, KD, VD, QKV = ex.T, gp.vh, gp.KD, gp.VD, gp.QKV
        interp = bool(ex.interpret)
        nb = self._ckpt_bufs(scr)
        hb = vh // SSM_BLOCKS  # heads per staged state block
        assert hb * SSM_BLOCKS == vh and hb * KD * VD == SSM_ROWS * 256, (vh, KD, VD)
        per = QKV // 256
        assert per * 256 == QKV and 3 * per <= CONV_ROWS, QKV
        for i in range(ex.NS * T):
            s, t = divmod(i, T)
            buf = i % nb
            if i >= nb:  # the buffer's previous checkpoint has left
                self._wait_write(ctx, o, i - nb)
            for j in range(SSM_BLOCKS):
                r0 = i * vh + j * hb
                vals = scr["recb"][r0 : r0 + hb].astype(F32).reshape(hb * KD, VD)
                store_typed_f32(scr[f"pg_raw{buf}{j}"], vals, interp)
            cv = scr["convb"][s, t + 1 : t + 4]
            win = [
                cv[r : r + 1, c * 256 : (c + 1) * 256]
                for r in range(3)
                for c in range(per)
            ]
            pad = jnp.zeros((CONV_ROWS - 3 * per, 256), F32)
            crow = jnp.concatenate(win + [pad], axis=0)
            store_typed_f32(scr[f"pg_craw{buf}"], crow, interp)
            m = table_id(ctx, WRITE_BLOCKS, self._row(o), i)

            @pl.when(m != 0)
            def _(m=m, buf=buf):
                for c in self._write_copies(ctx, m, buf):
                    c.start()

    # Requests whose pool copies the last traced `prefetch` started (trace time; the
    # next `_gather` takes them).
    _inflight = 0

    def _bufs(self, gp: GDNParams, ex: ExecSpec) -> int:
        """Staging buffers the scratch holds: request `s` stages in `s % bufs`."""
        if not self.state_prefetch:
            return 2
        cap = CONV_PREFETCH_BUFS if _chunk_gather(gp, ex) else PREFETCH_BUFS
        return max(2, min(ex.NS, cap))

    @staticmethod
    def _staged(scr: Any) -> int:
        """Gather staging buffers present in `scr` (`_bufs` of the plan that built it)."""
        return scr["pg_sem"].shape[0]

    @staticmethod
    def _ckpt_bufs(scr: Any) -> int:
        """Checkpoint write staging buffers present in `scr`."""
        return scr["pg_wsem"].shape[0]

    def prefetch(self, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        """Start the gather's first requests' copies, one per staging buffer (the chunk
        gather: their conv histories only)."""
        if not self.state_prefetch:
            return
        ssm = not _chunk_gather(ctx.block_params(self.name), ctx.ex)
        o, nb = ctx.stream.sp.block_ord(l, self.name), self._staged(ctx.scr)
        self._drain_writes(ctx, o)
        self._inflight = min(ctx.ex.NS, nb)
        for s in range(self._inflight):
            for c in self._copies(ctx, o, s, s % nb, ssm):
                c.start()

    def _gather(self, ctx: Any, o: Any, direct: bool = False, ssm: bool = True) -> None:
        """Layer `o`'s pool states -> `pg_rec` (`REC`) / `pg_conv` (f32 history rows).

        `direct`: the states go to each request's first `recb` row group instead
        (the slot `rec_in` would copy them to), once the previous GDN layer's
        `recb` write-back has drained; `gdn_in` then skips both. `ssm=False` (chunk
        gather): only the conv history; the chunks read their states (`_ChunkIn`).
        The first `_inflight` requests' copies are already in flight (`prefetch`)."""
        ex, scr = ctx.ex, ctx.scr
        lay = self.lin_in_layout(ctx.g, ex)
        vh, KD, VD, QKV = lay.vh, lay.KD, lay.VD, lay.QKV
        NS = ex.NS
        interp = bool(ex.interpret)
        if direct:
            rec_dst, rec_stride = scr["recb"], (ex.T if ex.VER else 1) * vh
            if "gdn_state" not in ctx.skip and not self.writes_ckpts(ex):

                @pl.when(o > 0)
                def _():
                    pltpu.make_async_copy(
                        rec_dst,
                        ctx.O["rec_ckpt" if ex.VER else "rec"].at[0],
                        scr["st_sem"].at[3],
                    ).wait()

        elif ssm:
            rec_dst, rec_stride = scr["pg_rec"], vh
        scr["pg_conv"][...] = jnp.zeros(scr["pg_conv"].shape, F32)
        started, self._inflight = self._inflight, 0
        if not started:  # else `prefetch` drained them
            self._drain_writes(ctx, o)
        nb = self._staged(scr)
        # Every staging buffer holds a request in flight: request `s + nb` refills buffer
        # `s % nb` once request `s` has been read out of it.
        for s in range(started, min(NS, nb)):
            for c in self._copies(ctx, o, s, s % nb, ssm):
                c.start()
        for s in range(NS):
            buf = s % nb
            for c in self._copies(ctx, o, s, buf, ssm):
                c.wait()
            keep = table_id(ctx, HAS_STATE, self._row(o), s) != 0
            if ssm:
                state = _pool_state(
                    [scr[f"pg_raw{buf}{j}"] for j in range(SSM_BLOCKS)],
                    interp,
                    vh,
                    KD,
                    VD,
                )
                rec_dst[s * rec_stride : s * rec_stride + vh] = jnp.where(
                    keep, state, 0.0
                ).astype(REC)
            crow = _typed_f32(scr[f"pg_craw{buf}"], interp, 256)  # [16, 256]
            per = QKV // 256
            for r in range(3):
                for c in range(per):
                    scr["pg_conv"][s, r : r + 1, c * 256 : (c + 1) * 256] = jnp.where(
                        keep, crow[r * per + c : r * per + c + 1], 0.0
                    )
            if s + nb < NS:
                for c in self._copies(ctx, o, s + nb, buf, ssm):
                    c.start()

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        o = ctx.stream.sp.block_ord(l, self.name)
        gp = ctx.block_params(self.name)
        chunked = _chunk_gather(gp, ctx.ex)
        direct = not chunked and _gather_into_recb(gp, ctx.ex)
        with ctx.sc("gdn_pool_gather"):
            self._gather(ctx, o, direct, ssm=not chunked)
        st = {**ctx.ST, "conv": _LayerView(ctx.scr["pg_conv"])}
        if chunked:
            row = self._row
            st["rec_chunk_in"] = lambda ctx, gp, o, *a: _ChunkIn(ctx, gp, row(o), *a)
        elif direct:
            st["rec_in_recb"] = True
        else:
            st["rec"] = _LayerView(ctx.scr["pg_rec"])
        if gp.GCH and self.writes_ckpts(ctx.ex):
            row = self._row
            blk = self
            st["ckpt_out"] = lambda *_: None
            st["rec_chunk_out"] = lambda ctx, gp, o, j, s, n: _ChunkOut(
                blk, ctx, gp, o, row(o), j, s, n
            )
        elif self.overlaps_ckpts(ctx.ex):
            # written by `during_reduce`; the key must stay set: it also stops the conv
            # history output DMAs (`conv.py`) and the GDN block's `rec` output copy
            st["ckpt_out"] = lambda *_: None
            self._ckpts_owed += 1
        elif self.writes_ckpts(ctx.ex):
            st["ckpt_out"] = self._write_ckpts
        return super().emit(dataclasses.replace(ctx, ST=st), l, slot)

    def during_reduce(self, ctx: Any, l: Any, slot: Any) -> None:  # noqa: E741
        """`ckpt_overlap`: the layer's checkpoint writes, off the path to the all-reduce
        (`recb` / `convb` hold the layer's states until the next GDN layer)."""
        if not self.overlaps_ckpts(ctx.ex):
            return
        self._ckpts_owed -= 1
        gp = ctx.block_params(self.name)
        if gp.GCH or "gdn_state" in ctx.skip:
            return
        with ctx.sc("gdn_ckpt"):
            self._write_ckpts(ctx, gp, ctx.stream.sp.block_ord(l, self.name))

    # Trace time: `emit`s under `ckpt_overlap` whose `during_reduce` is not traced yet.
    _ckpts_owed = 0

    def prologue(self, ctx: Any) -> None:
        self._ckpts_owed = (
            0  # per kernel trace (a failed earlier trace may have left some)
        )
        super().prologue(ctx)

    def epilogue(self, ctx: Any) -> None:
        assert self._ckpts_owed == 0, "ckpt_overlap needs the wrapper's during_reduce"
        if not self.writes_ckpts(ctx.ex):
            super().epilogue(ctx)
            return
        gp = ctx.block_params(self.name)
        self._drain_writes(ctx, gp.NGDN)

    def host_update_states(self, g, ex, pos, states, raw_outputs):
        if self.writes_ckpts(ex):  # interpret mode returns the written pool
            return {POOL: raw_outputs[POOL]} if POOL in raw_outputs else {}
        return {
            "conv_ckpt": raw_outputs["conv_ckpt"],
            "rec_ckpt": raw_outputs["rec_ckpt"],
        }
