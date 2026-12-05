# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE sublayer of a prefill window on the expert-TP storage of decode.

Same call as :mod:`prefill_moe` (layout ``own``: rank ``r`` owns window rows
``[r * own, (r + 1) * own)`` and leaves their BF16 MoE output), but the routed
experts are read from decode's per-layer blobs (``ExpertSpec`` layout ``tp``):
rank ``r`` (shard ``s``) holds the intermediate columns ``width * t ..
width * (t + 1) - 1``, ``t = s % split``, of the experts of group ``s //
split``, so every expert is stored once. The router, the row quantization, the
row all-gather and the shared expert are :class:`prefill_moe.PrefillMoE`'s.

1. **Global list**: every rank's counts by expert go to every rank, so each
   rank knows where its own routes fall in the window's expert-major list
   (global expert, then row). It writes its routes (``row | BF16 row maximum``
   and the FP32 weight) at their positions of a zeroed list; the rank lists,
   exchanged and summed, are the whole list.
2. **Passes**: of up to ``max(bodies)`` rows of one of the group's experts,
   ordered by body size, so each body size is one pipelined loop.
3. **Phase 1**: every pass's gate/up products over the gathered FP8 rows, the
   SwiGLU rounded to BF16 and quantized per row to FP8 over this rank's
   columns (the row maximum of this rank's columns); the FP8 intermediates
   stay in VMEM, their row scales go to SMEM.
4. **Phase 2**, for each sweep of output columns: every pass's down product
   scattered into an FP32 partial of the window rows (``+= row * (weight *
   scale)``), then the partial summed over the two cores of the chip in FP32
   (each core half of the row stripes), rounded to BF16, sent to the row
   owners, and summed there in FP32 over the chips in order while the next
   sweep runs.

A row's partial is summed in the order of its experts' passes, which depends
on the window's other routes (FP32 association). A row's output is the BF16
of the owner's FP32 total, times 1.5 in BF16, plus the shared expert's BF16
output, as in the EP form.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed
from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    layered,
    prefill_moe,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import dot_f32, round_up

BF16, F32, FP8, I32, U32 = (
    jnp.bfloat16,
    jnp.float32,
    jnp.float8_e4m3fn,
    jnp.int32,
    jnp.uint32,
)
LANES = 128
BLOCK = routed.BLOCK
PACK = routed.PACK
ROW_MASK = prefill_moe.ROW_MASK
ROUTE_SCALE = prefill_moe.ROUTE_SCALE
FP8_MAX = prefill_moe.FP8_MAX
SLOTS = prefill_moe.SLOTS
MID_ROWS = 32  # an FP8 intermediate slot: a pass's rows rounded up to this
OUT_ROWS = 32  # own rows per owner-sum step
SCATTER_ROWS = 8  # pass rows whose loads precede their stores
PACK_SLOTS = 4  # tiles of the partial's pack pipeline
SCATTER_COLS = 1024  # output columns scattered together
# VMEM scratch of the layer's two parts (the rest lives through the kernel).
FRONT = (
    "x_buf", "router", "bias", "logits", "q_buf",
    "s_x", "s_xs", "s_mid", "s_midq", "s_sgu", "s_sd", "s_out",
)  # fmt: skip
BACK = ("sums", "stage", "lhs", "wire_v", "pair_v", "in_v", "y_out", "sh_buf")
# Scratch a kernel call may plan (the rest of the limit: Mosaic's own).
VMEM_BUDGET = prefill_moe.VMEM_LIMIT - (2 << 20)


@dataclasses.dataclass(frozen=True)
class PrefillMoETPSpec(prefill_moe.PrefillMoESpec):
    """One prefill MoE site over the expert-TP blobs."""

    bodies: tuple[int, ...] = (8, 16, 32, 64)
    slots: int = 4  # blobs of the gate/up ring
    tile: int = 128
    split: int = routed.SPLIT
    # Phase 2 ring: visits ahead.
    down_slots: int = 6
    # Unrolled pass pairs of phase 2.
    down_unroll: int = 2
    sweeps: tuple[int, ...] = ()  # output columns per sweep; empty: by window
    # Kernel calls over the window, each on ``own / row_tiles`` own rows of
    # every rank (the FP32 partial and the intermediates grow with the
    # window's rows); 0: the fewest whose scratch fits VMEM.
    row_tiles: int = 0

    def __post_init__(self):
        if not self.row_tiles:
            object.__setattr__(self, "row_tiles", self._default_row_tiles())
        if self.own % self.row_tiles:
            raise ValueError("row tiles must split every rank's own rows evenly")
        if self.row_tiles > 1:
            self.kernel_tiles()  # the tile's own checks
            return
        if not self.sweeps:
            object.__setattr__(self, "sweeps", self._default_sweeps())
        if self.window % (self.ranks * 16):
            raise ValueError("the window must give every rank whole 16-row tiles")
        if self.window > ROW_MASK + 1:
            raise ValueError("sorted-list entries hold the row in 16 bits")
        if self.hidden % (8 * LANES) or self.experts % self.groups:
            raise ValueError("hidden must be whole 1024-column tiles, experts by group")
        if self.experts > 3 * LANES or self.topk > SLOTS:
            raise ValueError("at most 384 experts and 8 picks")
        if self.own % self.tile_rows or self.tile_rows % 16:
            raise ValueError("own rows must be whole 16-row router tiles")
        if any(b % SCATTER_ROWS for b in self.bodies) or list(self.bodies) != sorted(
            self.bodies
        ):
            raise ValueError("bodies: ascending multiples of 8 rows")
        if self.max_body % MID_ROWS:
            raise ValueError("the largest body must be whole intermediate slots")
        if sum(self.sweeps) != self.hidden or any(
            c % max(self.expert_spec().blob_lanes, LANES) for c in self.sweeps
        ):
            raise ValueError("sweeps: whole down groups covering the hidden columns")
        if self.shard_of_rank and sorted(self.shard_of_rank) != list(range(self.ranks)):
            raise ValueError("shard_of_rank must permute the ranks")

    def _default_row_tiles(self) -> int:
        for k in range(1, self.own // 16 + 1):
            if self.own % k:
                continue
            try:
                tile = dataclasses.replace(self, window=self.window // k, row_tiles=1)
            except ValueError:
                continue
            if tile.vmem_bytes() <= VMEM_BUDGET:
                return k
        raise ValueError(f"no row tiling of window {self.window} fits VMEM")

    def kernel_tiles(self) -> tuple[PrefillMoETPSpec, int]:
        if self.row_tiles == 1:
            return self, 1
        tile = dataclasses.replace(
            self, window=self.window // self.row_tiles, row_tiles=1
        )
        return tile, self.row_tiles

    def vmem_bytes(self) -> int:
        """VMEM scratch: the kernel-long part and the larger scoped part."""

        def size(refs) -> int:
            return sum(
                int(np.prod(v.shape)) * jnp.dtype(v.dtype).itemsize
                for v in refs.values()
                if getattr(v, "memory_space", None) == pltpu.VMEM
            )

        return size(self.scratch()) + max(map(size, self.scoped_scratch().values()))

    def _default_sweeps(self) -> tuple[int, ...]:
        """Whole rows for small windows; up to 2048 rows two sweeps (each
        sweep costs its passes again), the larger first; past that
        2048-column sweeps, or one down group per sweep where those do not
        fit VMEM (fewer row tiles: each tile reads the experts again)."""
        h, unit = self.hidden, max(self.expert_spec().blob_lanes, LANES)
        if self.window <= 512 or h <= 2048:
            return (h,)
        if self.window <= 2048:
            first = -(-h // (2 * unit)) * unit
            return (first, h - first)
        rest = h % 2048
        wide = (2048,) * (h // 2048) + ((rest,) if rest else ())
        if dataclasses.replace(self, sweeps=wide).vmem_bytes() <= VMEM_BUDGET:
            return wide
        return (unit,) * (h // unit)

    @property
    def groups(self) -> int:
        return self.ranks // self.split

    @property
    def local_experts(self) -> int:
        return self.experts // self.groups

    @property
    def xg_rows(self) -> int:  # the gathered rows are u32 words of four FP8 tiles
        return self.lane_blocks // 4

    @property
    def pairs(self) -> int:
        """Routes of the window; list entry ``pairs`` is the sink."""
        return self.window * self.topk

    @property
    def list_rows(self) -> int:
        return round_up(round_up(self.pairs + self.max_body, LANES) // LANES, 8)

    @property
    def max_passes(self) -> int:
        return round_up(self.local_experts + self.pairs // self.max_body + 1, LANES)

    @property
    def mid_rows(self) -> int:
        rows = (
            round_up(self.pairs + (MID_ROWS - 1) * self.local_experts, MID_ROWS)
            + MID_ROWS
        )
        shared = 2 * (self.hidden + self.shared_inter) if self.shared else 0
        return round_up(max(rows, shared), MID_ROWS)

    @property
    def sum_blocks(self) -> int:
        return max(max(self.sweeps) // LANES, self.xg_rows)

    @property
    def pack_rows(self) -> int:
        return min(self.own, 64)

    @property
    def out_rows(self) -> int:
        return min(self.own, OUT_ROWS)

    def expert_spec(self, rows: int | None = None) -> routed.ExpertSpec:
        return routed.ExpertSpec(
            layout="tp",
            rows=rows or self.max_body,
            hidden=self.hidden,
            intermediate=self.intermediate,
            logical=self.logical,
            experts=self.experts,
            ranks=self.ranks,
            split=self.split,
            slots=self.slots,
        )

    @property
    def gate_up_rows(self) -> int:
        """Blob rows the gate/up phase reads."""
        return self.expert_spec().down_at

    @property
    def max_down_rows(self) -> int:
        es = self.expert_spec()
        return max(self.sweeps) // es.blob_lanes * es.down_group_rows

    def workspace(self) -> dict[str, jax.ShapeDtypeStruct]:
        sds = jax.ShapeDtypeStruct
        return {
            "xg": sds((self.window, self.xg_rows, LANES), U32),
            "list_all": sds((self.ranks, 2 * self.list_rows, LANES), I32),
            "wire": sds((self.window, self.lane_blocks, LANES), BF16),
            "pair_in": sds((self.ranks // 2, self.own, self.lane_blocks, LANES), U32),
            "inbox": sds((self.ranks, self.own, self.lane_blocks, LANES), BF16),
            "shared_out": sds((self.own if self.shared else 8, self.hidden), BF16),
        }

    def scratch(self) -> dict[str, Any]:
        """The scratch held for the whole kernel; :meth:`scoped_scratch`
        holds the rest."""
        scoped = {k for phase in self.scoped_scratch().values() for k in phase}
        return {k: v for k, v in self._scratch().items() if k not in scoped}

    def scoped_scratch(self) -> dict[str, dict[str, Any]]:
        """VMEM of one part of a layer: ``front`` (the router, the row
        quantization and the shared expert, up to the list) and ``back`` (the
        passes and the reduce-scatter)."""
        full = self._scratch()
        return {
            phase: {k: full[k] for k in names if k in full}
            for phase, names in (("front", FRONT), ("back", BACK))
        }

    def _scratch(self) -> dict[str, Any]:
        t, h, e, b = self.tile_rows, self.hidden, self.experts, self.max_body
        es = self.expert_spec()
        vmem, smem, dma = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
        b32 = max(MID_ROWS, b)
        out = {
            "x_buf": vmem((2, t, h), BF16),
            "router": vmem((h, e), BF16),
            "bias": vmem((1, e), F32),
            "logits": vmem((t, e), BF16),
            "q_buf": vmem((2, t, self.xg_rows, LANES), U32),
            "own_ids": vmem((self.own, LANES), I32),
            "own_w": vmem((self.own, LANES), F32),
            "pos_v": vmem((SLOTS, self.own), I32),
            "own_entry_v": vmem((self.scale_rows, LANES), I32),
            "cnt_v": vmem((self.ranks, 8, LANES), I32),
            "tab_v": vmem((2, 8, LANES), I32),
            "list_v": vmem((2 * self.list_rows, LANES), I32),
            "list_zero": vmem((2 * self.list_rows, LANES), I32),
            "list_in": vmem((self.ranks, 2 * self.list_rows, LANES), I32),
            "sums": vmem((self.window + 1, self.sum_blocks, LANES), U32),
            "stage": vmem((b32, self.xg_rows, LANES), U32),
            "stage_s": vmem((2, b, LANES), F32),
            "lhs": vmem((2, b32, h), FP8),
            "mid": vmem((self.mid_rows, round_up(es.width, LANES)), FP8),
            "ms_v": vmem((self.max_passes, LANES), F32),
            "ring": vmem(
                (
                    max(
                        self.slots * self.gate_up_rows,
                        self.down_slots * self.max_down_rows,
                    ),
                    es.blob_lanes,
                ),
                U32,
            ),
            "wire_v": vmem(
                (PACK_SLOTS, self.pack_rows, max(self.sweeps) // LANES, LANES), BF16
            ),
            "pair_v": vmem(
                (PACK_SLOTS, self.pack_rows, max(self.sweeps) // LANES, LANES), U32
            ),
            "in_v": vmem(
                (2, self.ranks // 2, self.out_rows, max(self.sweeps) // LANES, LANES),
                BF16,
            ),
            "y_out": vmem((2, self.out_rows, max(self.sweeps)), BF16),
            "sh_buf": vmem((2, self.out_rows, max(self.sweeps)), BF16),
            "pos_s": smem((SLOTS, self.own), I32),
            "own_entry_s": smem((self.scale_rows, LANES), I32),
            "own_w_s": smem((self.own, LANES), F32),
            "list_s": smem((2 * self.list_rows, LANES), I32),
            "tab_s": smem((2, 8, LANES), I32),
            "plan_s": smem((4, self.max_passes), I32),
            "ms_s": smem((self.max_passes, LANES), F32),
            "state": smem((8,), I32),
            "cls": smem((2, 8), I32),
            "x_sem": dma((2,)),
            "q_sem": dma((2,)),
            "w_sem": dma((2,)),
            "meta_sem": dma((6,)),
            "cnt_send": dma((1,)),
            "cnt_recv": dma((1,)),
            "list_send": dma((1,)),
            "list_recv": dma((1,)),
            "ag_send": dma((3, 4)),
            "ag_recv": dma((3, 4)),
            "ring_sem": dma((self.slots,)),
            "down_sem": dma((self.down_slots,)),
            "wire_sem": dma((PACK_SLOTS,)),
            "pair_sem": dma((PACK_SLOTS,)),
            "pair_send": dma((len(self.sweeps), self.ranks // 2)),
            "pair_recv": dma((len(self.sweeps), self.ranks // 2)),
            "rs_send": dma((len(self.sweeps),)),
            "rs_recv": dma((len(self.sweeps),)),
            "in_sem": dma((2,)),
            "sh_sem": dma((2,)),
            "y_sem": dma((2,)),
        }
        if self.shared:
            r, si = self.shared_chunk_rows, self.shared_inter
            cols, dcols = prefill_moe.SHARED_COLS, prefill_moe.SHARED_OUT_COLS
            # The shared expert's weight chunks live in ``mid`` (unused until
            # the passes start).
            out |= {
                "s_x": vmem((r, h), FP8),
                "s_xs": vmem((r, LANES), F32),
                "s_mid": vmem((r, si), BF16),
                "s_midq": vmem((r, si), FP8),
                "s_sgu": vmem((2, 2, 1, cols), F32),
                "s_sd": vmem((2, 1, dcols), F32),
                "s_out": vmem((2, r, dcols), BF16),
                "s_sem": dma((2, 4)),
                "s_out_sem": dma((2,)),
            }
        return out

    def build(self, weights: dict, refs: dict, rank) -> PrefillMoETP:
        return PrefillMoETP(self, weights, refs, rank)


def _bytes4(a, b, c, d):
    """The 4x4 byte transpose of u32 words: result ``k`` holds byte ``k`` of
    ``a, b, c, d`` in bytes 0 to 3."""
    lo, hi = jnp.uint32(0x00FF00FF), jnp.uint32(0xFF00FF00)
    ab0 = (a & lo) | ((b & lo) << 8)
    ab1 = ((a & hi) >> 8) | (b & hi)
    cd0 = (c & lo) | ((d & lo) << 8)
    cd1 = ((c & hi) >> 8) | (d & hi)
    l16, h16 = jnp.uint32(0xFFFF), jnp.uint32(0xFFFF0000)
    return (
        (ab0 & l16) | (cd0 << 16),
        (ab1 & l16) | (cd1 << 16),
        (ab0 >> 16) | (cd0 & h16),
        (ab1 >> 16) | (cd1 & h16),
    )


class PrefillMoETP(prefill_moe.PrefillMoE):
    """The prefill MoE of ``spec`` over HBM ``weights`` and scratch ``refs``."""

    # pyrefly: ignore[bad-override-mutable-attribute]  (the TP spec extends it)
    spec: PrefillMoETPSpec

    def __init__(self, spec: PrefillMoETPSpec, weights: dict, refs: dict, rank):
        self.spec, self.weights, self.refs, self.rank = spec, weights, refs, rank
        self.shard = (
            rank
            if not spec.shard_of_rank
            else prefill_moe._select_static(spec.shard_of_rank, rank)
        )
        self.es = spec.expert_spec()
        self.group = lax.div(self.shard, jnp.int32(spec.split))
        position = lax.rem(self.shard, jnp.int32(spec.split))
        start = position * self.es.width
        self.boundary = jnp.minimum(self.es.width, (start // BLOCK + 1) * BLOCK - start)

    def _row_words(self, q):
        t = q.shape[0]
        return pltpu.bitcast(q.reshape(t, self.spec.lane_blocks, LANES), U32)

    def _shared_gu_ref(self, slot: int, half: int):
        cols, h = prefill_moe.SHARED_COLS, self.spec.hidden
        return self.refs["mid"].at[pl.ds(slot * h, h), pl.ds(half * cols, cols)]

    def _shared_down_ref(self, slot: int):
        cols, si = prefill_moe.SHARED_OUT_COLS, self.spec.shared_inter
        return self.refs["mid"].at[
            pl.ds(2 * self.spec.hidden + slot * si, si), pl.ds(0, cols)
        ]

    # -- the global list ----------------------------------------------------------

    def _wipe_list(self):
        return pltpu.make_async_copy(
            self.refs["list_zero"], self.refs["list_s"], self.refs["meta_sem"].at[0]
        )

    def build_list(self):
        """Own routes into the window's expert-major list, exchanged and
        summed into ``list_s`` (entries, then weights from row ``list_rows``);
        the total counts and starts by expert into ``tab_s``."""
        spec, refs = self.spec, self.refs
        t, n_tiles = spec.tile_rows, spec.own // spec.tile_rows
        width = spec.expert_rows * LANES
        elane = lax.broadcasted_iota(I32, (t, width), 1)
        er = spec.expert_rows

        def onehot(i):
            ids = refs["own_ids"][pl.ds(i * t, t)]
            oh = jnp.zeros((t, width), F32)
            for k in range(spec.topk):
                oh = oh + jnp.where(elane == ids[:, k : k + 1], 1.0, 0.0)
            return ids, oh

        counts = jnp.zeros((1, width), F32)
        for i in range(n_tiles):
            counts = counts + jnp.sum(onehot(i)[1], axis=0, keepdims=True)
        refs["cnt_v"][self.rank, pl.ds(0, er)] = prefill_moe._lanes_to_rows(
            counts.astype(I32), er
        )
        sem = refs["meta_sem"]
        mine = refs["cnt_v"].at[self.rank]
        sends = []
        for offset in range(1, spec.ranks):
            copy = pltpu.make_async_remote_copy(
                src_ref=mine,
                dst_ref=mine,
                send_sem=refs["cnt_send"].at[0],
                recv_sem=refs["cnt_recv"].at[0],
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            sends.append(copy)
        for copy in sends:
            copy.wait_recv()
        per_rank = jnp.concatenate(
            [
                prefill_moe._rows_to_lanes(refs["cnt_v"][r, pl.ds(0, er)])
                for r in range(spec.ranks)
            ],
            axis=0,
        )  # [ranks, experts]
        rankv = lax.broadcasted_iota(I32, per_rank.shape, 0)
        total = jnp.sum(per_rank, axis=0, keepdims=True)
        before = jnp.sum(
            jnp.where(rankv < self.rank, per_rank, 0), axis=0, keepdims=True
        )
        starts = prefill_moe.exclusive_prefix(total.astype(F32)).astype(I32)
        refs["tab_v"][0, pl.ds(0, er)] = prefill_moe._lanes_to_rows(total, er)
        refs["tab_v"][1, pl.ds(0, er)] = prefill_moe._lanes_to_rows(starts, er)
        self._tab = pltpu.make_async_copy(refs["tab_v"], refs["tab_s"], sem.at[5])
        self._tab.start()
        base = (starts + before).astype(F32)

        lower = (
            lax.broadcasted_iota(I32, (t, t), 1) < lax.broadcasted_iota(I32, (t, t), 0)
        ).astype(BF16)
        carry = jnp.zeros((1, width), F32)
        for i in range(n_tiles):
            ids, oh = onehot(i)
            prefix = dot_f32(lower, oh.astype(BF16))
            at = base + carry + prefix
            carry = carry + jnp.sum(oh, axis=0, keepdims=True)
            cols = []
            for k in range(SLOTS):
                if k < spec.topk:
                    e = ids[:, k : k + 1]
                    p = jnp.sum(jnp.where(elane == e, at, 0.0), axis=1, keepdims=True)
                    p = jnp.where(e < spec.experts, p.astype(I32), spec.pairs)
                else:
                    p = jnp.full((t, 1), spec.pairs, I32)
                cols.append(jnp.broadcast_to(p, (t, LANES)).T[0:1])
            refs["pos_v"][:, pl.ds(i * t, t)] = jnp.concatenate(cols, axis=0)
        for copy in sends:
            copy.wait_send()
        copies = [
            pltpu.make_async_copy(refs["pos_v"], refs["pos_s"], sem.at[1]),
            pltpu.make_async_copy(refs["own_entry_v"], refs["own_entry_s"], sem.at[2]),
            pltpu.make_async_copy(refs["own_w"], refs["own_w_s"], sem.at[3]),
        ]
        for copy in copies:
            copy.start()
        self._wipe_list().wait()
        for copy in copies:
            copy.wait()
        pos, lst, own_entry, own_w = (
            refs["pos_s"],
            refs["list_s"],
            refs["own_entry_s"],
            refs["own_w_s"],
        )
        lr = spec.list_rows

        @pl.loop(0, spec.own // 2)
        def _(j):  # every load of the step before its stores
            rows = [2 * j + u for u in range(2)]
            entries = [own_entry[r // LANES, r % LANES] for r in rows]
            targets = [[pos[k, r] for k in range(spec.topk)] for r in rows]
            weights = [
                [lax.bitcast_convert_type(own_w[r, k], I32) for k in range(spec.topk)]
                for r in rows
            ]
            for entry, row_targets, row_w in zip(entries, targets, weights):
                for p, w in zip(row_targets, row_w):
                    lst[p // LANES, p % LANES] = entry
                    lst[lr + p // LANES, p % LANES] = w

        send = refs["list_all"].at[self.rank]
        copy = pltpu.make_async_copy(refs["list_s"], send, sem.at[0])
        copy.start()
        copy.wait()
        sends = []
        for offset in range(1, spec.ranks):
            rc = pltpu.make_async_remote_copy(
                src_ref=send,
                dst_ref=send,
                send_sem=refs["list_send"].at[0],
                recv_sem=refs["list_recv"].at[0],
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            rc.start()
            sends.append(rc)
        self._list_sends = sends

    def finish_list(self):
        """Wait for the peers' lists; the whole list in ``list_s``."""
        spec, refs = self.spec, self.refs
        for rc in self._list_sends:
            rc.wait_recv()
        sem = refs["meta_sem"]
        rows = pltpu.make_async_copy(refs["list_all"], refs["list_in"], sem.at[4])
        rows.start()
        rows.wait()
        acc = refs["list_in"][0]
        for r in range(1, spec.ranks):
            acc = acc + refs["list_in"][r]
        refs["list_v"][...] = acc
        copy = pltpu.make_async_copy(refs["list_v"], refs["list_s"], sem.at[4])
        copy.start()
        copy.wait()
        for rc in self._list_sends:
            rc.wait_send()

    # -- passes -------------------------------------------------------------------

    def _ent(self, i):
        return self.refs["list_s"].reshape(-1)[i]

    def _wt(self, i):
        i = i + self.spec.list_rows * LANES
        return lax.bitcast_convert_type(self.refs["list_s"].reshape(-1)[i], F32)

    def plan(self):
        """The group's passes ordered by body size (``plan_s``: local expert,
        first list entry, rows, intermediate slot); returns the class
        boundaries [len(bodies) + 1]."""
        spec, refs = self.spec, self.refs
        tab, plan, cls = refs["tab_s"], refs["plan_s"], refs["cls"]
        nb, b = len(spec.bodies), spec.max_body
        first = self.group * spec.local_experts

        def cls_of(n):  # the smallest body that holds n rows
            c = jnp.int32(0)
            for small in spec.bodies[:-1]:
                c = c + (n > small).astype(I32)
            return c

        def count_of(e):
            eg = first + e
            return tab[0, eg // LANES, eg % LANES], tab[1, eg // LANES, eg % LANES]

        for k in range(nb):
            cls[0, k] = jnp.int32(0)

        @pl.loop(0, spec.local_experts)
        def _(e):
            n, _unused = count_of(e)
            full = lax.div(n, jnp.int32(b))
            rem = n - full * b
            cls[0, nb - 1] = cls[0, nb - 1] + full

            @pl.when(rem > 0)
            def _():
                c = cls_of(rem)
                cls[0, c] = cls[0, c] + 1

        at = jnp.int32(0)
        for k in range(nb):
            cls[1, k] = at
            at = at + cls[0, k]
        refs["state"][0] = jnp.int32(0)

        @pl.loop(0, spec.local_experts)
        def _(e):
            n, start = count_of(e)
            full = lax.div(n, jnp.int32(b))
            rem = n - full * b
            slot0 = refs["state"][0]

            @pl.loop(0, full)
            def _(p):
                at = cls[1, nb - 1]
                cls[1, nb - 1] = at + 1
                plan[0, at] = e
                plan[1, at] = start + p * b
                plan[2, at] = jnp.int32(b)
                plan[3, at] = slot0 + p * (b // MID_ROWS)

            @pl.when(rem > 0)
            def _():
                c = cls_of(rem)
                at = cls[1, c]
                cls[1, c] = at + 1
                plan[0, at] = e
                plan[1, at] = start + full * b
                plan[2, at] = rem
                plan[3, at] = slot0 + full * (b // MID_ROWS)

            refs["state"][0] = (
                slot0
                + full * (b // MID_ROWS)
                + lax.div(rem + MID_ROWS - 1, jnp.int32(MID_ROWS))
            )

        return self._bounds()

    def _bounds(self):
        """The passes' class boundaries [len(bodies) + 1] from ``cls``."""
        bounds = [jnp.int32(0)]
        for k in range(len(self.spec.bodies)):
            bounds.append(bounds[-1] + self.refs["cls"][0, k])
        return bounds

    # -- phase 1: gate/up -------------------------------------------------------------

    def _gu_copy(self, g):
        spec, refs = self.spec, self.refs
        s, gr = lax.rem(g, spec.slots), spec.gate_up_rows
        return layered.copy(
            self.weights["x_w"],
            self._layer,
            (refs["plan_s"][0, g], pl.ds(0, gr)),
            refs["ring"].at[pl.ds(s * gr, gr)],
            refs["ring_sem"].at[s],
        )

    def _gu_start(self, npass):
        for j in range(self.spec.slots):

            @pl.when(j < npass)
            def _(j=j):
                self._gu_copy(jnp.int32(j)).start()

    def _stage_pass(self, body: int, g, par):
        """Pass ``g``'s rows from ``sums`` (the gathered rows) into ``lhs[par]``
        as FP8 and their maxima into ``stage_s[par]``."""
        spec, refs = self.spec, self.refs
        start = refs["plan_s"][1, g]
        for j in range(body // SCATTER_ROWS):
            idx = [j * SCATTER_ROWS + u for u in range(SCATTER_ROWS)]
            entries = [self._ent(start + i) for i in idx]
            rows = [
                refs["sums"][pl.ds(e & ROW_MASK, 1), pl.ds(0, spec.xg_rows)]
                for e in entries
            ]
            for i, row in zip(idx, rows):
                refs["stage"][pl.ds(i, 1)] = row
            for i, e in zip(idx, entries):
                amax = lax.bitcast_convert_type(e & ~ROW_MASK, F32)
                refs["stage_s"][par, pl.ds(i, 1)] = jnp.full((1, LANES), amax, F32)
        b32 = max(MID_ROWS, body)
        quarter, xr = b32 // 4, spec.xg_rows
        words = refs["stage"][pl.ds(0, b32)].reshape(quarter, 4, xr, LANES)
        cols = _bytes4(*[words[:, u].reshape(quarter, xr * LANES) for u in range(4)])
        for s, o in enumerate(cols):
            for k in range(xr):
                refs["lhs"][par, pl.ds(0, b32), pl.ds((4 * k + s) * LANES, LANES)] = (
                    pltpu.bitcast(o[:, k * LANES : (k + 1) * LANES], FP8)
                )

    def _tail(self, blob, b, par, body):
        es, refs = self.es, self.refs
        tiles = es.blob_lanes // LANES
        at = es.tail_at + b * es.tail_rows
        w = jnp.concatenate(
            [
                routed._widen(blob[at : at + es.tail_rows, t * LANES : (t + 1) * LANES])
                for t in range(tiles)
            ],
            axis=0,
        )
        k = w.shape[0]
        parts = [
            dot_f32(refs["lhs"][par, pl.ds(0, body), c : c + k], w)
            for c in range(b * BLOCK, (b + 1) * BLOCK, k)
        ]
        tail = parts[0]
        if len(parts) == 2:
            tail = parts[0] + pltpu.roll(parts[1], LANES // 2, 1)
        row = es.scales_at + es.gate_up_blocks + b // tiles
        lane = b % tiles * LANES
        return tail * routed._as_f32(blob[row : row + 1, lane : lane + LANES])

    def _gate_up(self, body: int, g, par):
        es, refs, spec = self.es, self.refs, self.spec
        self._gu_copy(g).wait()
        gr = spec.gate_up_rows
        blob = refs["ring"].at[pl.ds(lax.rem(g, spec.slots) * gr, gr)]
        per, acc = BLOCK // PACK, None
        for b in range(es.gate_up_blocks):
            row = es.scales_at + b
            part = dot_f32(
                refs["lhs"][par, pl.ds(0, body), b * BLOCK : (b + 1) * BLOCK],
                routed._widen(blob[b * per : (b + 1) * per, :]),
            ) * routed._as_f32(blob[row : row + 1, :])
            if es.tail_lanes:
                part = jnp.concatenate([part, self._tail(blob, b, par, body)], axis=1)
            acc = part if acc is None else acc + part
        return acc

    def _intermediate(self, body: int, g, par, acc):
        """SwiGLU of pass ``g``'s gate/up, quantized per row into its slot of
        ``mid``; its row scales into lane ``i`` of ``ms_v[g]``."""
        es, refs = self.es, self.refs
        scale = refs["stage_s"][par, pl.ds(0, body), 0:1] / FP8_MAX
        rs = jnp.where(jnp.isfinite(scale) & (scale > 0), scale, 0.0)
        chunks = []
        for t in range(0, es.blob_lanes // LANES, 2):
            gate = acc[:, t * LANES : (t + 1) * LANES]
            up = acc[:, (t + 1) * LANES : (t + 2) * LANES]
            chunks.append(routed.swiglu(gate * rs, up * rs).astype(BF16))
        if es.tail_lanes:
            half = es.tail_lanes // 2
            tail = acc[:, es.blob_lanes :]
            up = pltpu.roll(tail, LANES - half, 1)
            lane = lax.broadcasted_iota(I32, tail.shape, 1)
            v = routed.swiglu(tail * rs, up * rs).astype(BF16)
            chunks.append(jnp.where(lane < half, v, jnp.zeros_like(v)))
        amax = functools.reduce(
            jnp.maximum, [jnp.max(jnp.abs(c), axis=-1, keepdims=True) for c in chunks]
        )
        scale = amax.astype(F32) / FP8_MAX
        ok = jnp.isfinite(scale) & (scale > 0)
        scale = jnp.where(ok, scale, 0.0)
        inv = jnp.where(ok, 1.0 / jnp.where(ok, scale, 1.0), 0.0).astype(BF16)
        q = jnp.concatenate(
            [jnp.where(ok, c * inv, jnp.zeros_like(c)) for c in chunks], axis=1
        )
        b32 = max(MID_ROWS, body)
        if body < b32:
            q = jnp.concatenate([q, jnp.zeros((b32 - body, q.shape[1]), BF16)], axis=0)
        refs["mid"][pl.ds(refs["plan_s"][3, g] * MID_ROWS, b32)] = q.astype(FP8)
        lane = lax.broadcasted_iota(I32, (body, LANES), 1)
        row = lax.broadcasted_iota(I32, (body, LANES), 0)
        diag = jnp.where(lane == row, jnp.broadcast_to(scale, (body, LANES)), 0.0)
        refs["ms_v"][pl.ds(g, 1)] = jnp.sum(diag, axis=0, keepdims=True)

    def _phase1(self, body: int, lo, hi, npass):
        """Passes ``lo .. hi - 1`` of one body size: the products of a pass
        overlap the previous one's SwiGLU and the next one's row staging."""

        def refill(g):
            @pl.when(g + self.spec.slots < npass)
            def _():
                self._gu_copy(g + self.spec.slots).start()

        @pl.when(hi > lo)
        def _():
            par = lambda g: lax.rem(g, 2)  # noqa: E731
            self._stage_pass(body, lo, par(lo))

            @pl.when(lo + 1 < hi)
            def _():
                self._stage_pass(body, lo + 1, par(lo + 1))

            acc = self._gate_up(body, lo, par(lo))
            refill(lo)

            def step(g, acc):
                nxt = self._gate_up(body, g, par(g))
                self._intermediate(body, g - 1, par(g - 1), acc)
                refill(g)
                self._stage_pass(body, jnp.minimum(g + 1, hi - 1), par(g + 1))
                return nxt

            acc = lax.fori_loop(lo + 1, hi, step, acc)
            self._intermediate(body, hi - 1, par(hi - 1), acc)

    # -- phase 2: down ----------------------------------------------------------

    def _dn_copy(self, g, c0: int, cols: int):
        spec, refs, es = self.spec, self.refs, self.es
        s, gr = lax.rem(g, spec.down_slots), es.down_group_rows
        n = cols // es.blob_lanes * gr
        return layered.copy(
            self.weights["x_w"],
            self._layer,
            (refs["plan_s"][0, g], pl.ds(es.down_at + c0 // es.blob_lanes * gr, n)),
            refs["ring"].at[pl.ds(s * spec.max_down_rows, n)],
            refs["down_sem"].at[s],
        )

    def _down(self, body: int, g, cols: int):
        """Pass ``g``'s down product over this sweep's columns, scaled per
        512-block: a list of [body, blob_lanes] FP32."""
        spec, refs, es = self.spec, self.refs, self.es
        b32, mw = max(MID_ROWS, body), round_up(es.width, LANES)
        blob = refs["ring"].at[
            pl.ds(lax.rem(g, spec.down_slots) * spec.max_down_rows, spec.max_down_rows)
        ]
        m = refs["mid"][pl.ds(refs["plan_s"][3, g] * MID_ROWS, b32)]
        col = lax.broadcasted_iota(I32, (b32, mw), 1)
        zero = jnp.zeros_like(m)
        lhs = jnp.concatenate(
            [
                jnp.where(col < self.boundary, m, zero),
                jnp.where(col < self.boundary, zero, m),
            ],
            axis=0,
        )[:, : es.width]
        gr, kr = es.down_group_rows, es.width // PACK
        outs = []
        for k in range(cols // es.blob_lanes):
            part = dot_f32(lhs, routed._widen(blob[k * gr : k * gr + kr, :]))
            seg = routed._as_f32(blob[k * gr + kr : k * gr + kr + 2, :])
            outs.append(part[:body] * seg[0:1] + part[b32 : b32 + body] * seg[1:2])
        return outs

    def _scatter(self, body: int, g, outs):
        """``sums[row] += rows * (weight * scale)`` for pass ``g``."""
        spec, refs, es = self.spec, self.refs, self.es
        start, n = refs["plan_s"][1, g], refs["plan_s"][2, g]
        ids, coef = [], []
        for i in range(body):
            ids.append(jnp.where(i < n, self._ent(start + i) & ROW_MASK, spec.window))
            coef.append(self._wt(start + i) * refs["ms_s"][g, i])
        per = min(max(es.blob_lanes, SCATTER_COLS), len(outs) * es.blob_lanes)
        each = per // es.blob_lanes
        sums = refs["sums"]
        for k in range(0, len(outs), each):
            v = jnp.concatenate(outs[k : k + each], axis=1).reshape(
                body, per // LANES, LANES
            )
            blocks = pl.ds(k * es.blob_lanes // LANES, per // LANES)
            for j in range(0, body, SCATTER_ROWS):
                rr = ids[j : j + SCATTER_ROWS]
                old = [
                    lax.bitcast_convert_type(sums[pl.ds(q, 1), blocks], F32) for q in rr
                ]
                for u, q in enumerate(rr):
                    total = old[u] + v[j + u : j + u + 1] * coef[j + u]
                    sums[pl.ds(q, 1), blocks] = lax.bitcast_convert_type(total, U32)

    def _phase2(self, body: int, lo, hi, npass, c0: int, cols: int):
        spec = self.spec

        def group(g0, count):
            gs = [g0 + u for u in range(count)]
            for g in gs:
                self._dn_copy(g, c0, cols).wait()
            for g in gs:
                self._scatter(body, g, self._down(body, g, cols))
            for g in gs:

                @pl.when(g + spec.down_slots < npass)
                def _(g=g):
                    self._dn_copy(g + spec.down_slots, c0, cols).start()

        @pl.when(hi > lo)
        def _():
            u, n = spec.down_unroll, hi - lo

            @pl.loop(0, lax.div(n, jnp.int32(u)))
            def _(k):
                group(lo + k * u, u)

            @pl.loop(lo + lax.div(n, jnp.int32(u)) * u, hi)
            def _(g):
                group(g, 1)

    # -- the reduce-scatter and the output --------------------------------------

    def _active_mask(self, valid):
        """Bit ``j``: stripe ``j`` has a row of some span."""
        spec = self.spec
        mask = jnp.int32(0)
        for j in range(spec.ranks):
            lo, hi = j * spec.own, (j + 1) * spec.own
            on = jnp.int32(0)
            for s in range(valid.shape[0] // 2):
                a, b = valid[2 * s], valid[2 * s + 1]
                on = on | jnp.where((jnp.maximum(a, lo) < jnp.minimum(b, hi)), 1, 0)
            mask = mask | (on << j)
        return mask

    def _active(self, j):
        return ((self._mask >> j) & 1) > 0

    def _zero_sums(self):
        spec, sums = self.spec, self.refs["sums"]

        @pl.loop(0, spec.ranks)
        def _(j):
            @pl.when(self._active(j))
            def _():
                sums[pl.ds(j * spec.own, spec.own)] = jnp.zeros(
                    (spec.own, spec.sum_blocks, LANES), U32
                )

    def _rs_copy(self, idx: int, c0: int, cols: int, peer, me):
        spec, refs = self.spec, self.refs
        blocks = pl.ds(c0 // LANES, cols // LANES)
        return pltpu.make_async_remote_copy(
            src_ref=refs["wire"].at[pl.ds(peer * spec.own, spec.own), blocks],
            dst_ref=refs["inbox"].at[me, :, blocks],
            send_sem=refs["rs_send"].at[idx],
            recv_sem=refs["rs_recv"].at[idx],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _pair_copy(self, idx: int, c0: int, cols: int, k: int, handler):
        """Stripe ``2 k + handler % 2`` of the other core's FP32 partial to
        the core of the pair that sums it (``handler``)."""
        spec, refs = self.spec, self.refs
        nb = cols // LANES
        stripe = 2 * k + (handler & 1)
        return pltpu.make_async_remote_copy(
            src_ref=refs["sums"].at[pl.ds(stripe * spec.own, spec.own), pl.ds(0, nb)],
            dst_ref=refs["pair_in"].at[k, :, pl.ds(c0 // LANES, nb)],
            send_sem=refs["pair_send"].at[idx, k],
            recv_sem=refs["pair_recv"].at[idx, k],
            device_id=(handler,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _pack_send(self, idx: int, c0: int, cols: int):
        """The partial's columns to the row owners: each core of a chip sums
        half of the stripes over both cores (FP32), rounds them to BF16 in
        ``wire`` and sends each to its owner as soon as it is stored. A
        pipeline of ``pack_rows``-row tiles: loads run two tiles ahead, stores
        two behind."""
        spec, refs = self.spec, self.refs
        own, p, nb = spec.own, spec.pack_rows, cols // LANES
        blocks = pl.ds(c0 // LANES, nb)
        tiles, half = own // p, spec.ranks // 2
        total = half * tiles
        partner = self.rank ^ 1

        def stripe(k):  # this core's k-th stripe
            return 2 * k + (self.rank & 1)

        def rows(u):
            return pl.ds(u % tiles * p, p)

        def load(u):
            return pltpu.make_async_copy(
                refs["pair_in"].at[u // tiles, rows(u), blocks],
                refs["pair_v"].at[u % PACK_SLOTS, :, pl.ds(0, nb)],
                refs["pair_sem"].at[u % PACK_SLOTS],
            )

        def store(u):
            return pltpu.make_async_copy(
                refs["wire_v"].at[u % PACK_SLOTS, :, pl.ds(0, nb)],
                refs["wire"].at[
                    pl.ds(stripe(u // tiles) * own + u % tiles * p, p), blocks
                ],
                refs["wire_sem"].at[u % PACK_SLOTS],
            )

        def load_start(u):
            k = u // tiles

            @pl.when(self._active(stripe(k)))
            def _():
                if u % tiles == 0:
                    self._pair_copy(idx, c0, cols, k, self.rank).wait_recv()
                load(u).start()

        def finish(u):
            k = u // tiles

            @pl.when(self._active(stripe(k)))
            def _():
                store(u).wait()
                if u % tiles == tiles - 1:
                    # The own stripe stays in ``wire``; the others go out.
                    @pl.when(stripe(k) != self.rank)
                    def _():
                        self._rs_copy(idx, c0, cols, stripe(k), self.rank).start()

        for k in range(half):

            @pl.when(self._active(2 * k + (partner & 1)))
            def _(k=k):
                self._pair_copy(idx, c0, cols, k, partner).start()

        ahead = PACK_SLOTS // 2
        for u in range(min(ahead, total)):
            load_start(u)
        for u in range(total):
            if u + ahead < total:
                load_start(u + ahead)

            @pl.when(self._active(stripe(u // tiles)))
            def _(u=u):
                load(u).wait()
                at = pl.ds(stripe(u // tiles) * own + u % tiles * p, p)
                mine = lax.bitcast_convert_type(refs["sums"][at, pl.ds(0, nb)], F32)
                other = lax.bitcast_convert_type(
                    refs["pair_v"][u % PACK_SLOTS, :, pl.ds(0, nb)], F32
                )
                refs["wire_v"][u % PACK_SLOTS, :, pl.ds(0, nb)] = (mine + other).astype(
                    BF16
                )
                store(u).start()

            if u >= ahead:
                finish(u - ahead)
        for u in range(max(total - ahead, 0), total):
            finish(u)
        for k in range(half):

            @pl.when(self._active(2 * k + (partner & 1)))
            def _(k=k):
                self._pair_copy(idx, c0, cols, k, partner).wait_send()

    def _peers(self):
        """The ranks whose stripes this rank exchanges: its core's on the
        other chips."""
        return [self.rank ^ offset for offset in range(2, self.spec.ranks, 2)]

    def _arrive(self, idx: int, c0: int, cols: int):
        @pl.when(self._active(self.rank))
        def _():
            for peer in self._peers():
                self._rs_copy(idx, c0, cols, peer, self.rank).wait_recv()

    def _finish_sends(self, idx: int, c0: int, cols: int):
        for peer in self._peers():

            @pl.when(self._active(peer))
            def _(peer=peer):
                self._rs_copy(idx, c0, cols, peer, self.rank).wait_send()

    def _owner_sum(self, c0: int, cols: int, y_hbm, shared_hbm):
        """Own rows, columns ``c0 ..``: the sum of the ranks' terms, the routed
        scale and the shared expert's output."""
        spec, refs = self.spec, self.refs
        r, nb = spec.out_rows, cols // LANES
        blocks = pl.ds(c0 // LANES, nb)
        steps = spec.own // r
        active = self._active(self.rank)

        def in_copy(step, slot, j):
            src = (
                refs["wire"].at[pl.ds(self.rank * spec.own + step * r, r), blocks]
                if j is None
                else refs["inbox"].at[j, pl.ds(step * r, r), blocks]
            )
            chip = (self.rank if j is None else j) >> 1
            return pltpu.make_async_copy(
                src,
                refs["in_v"].at[slot, chip, :, pl.ds(0, nb)],
                refs["in_sem"].at[slot],
            )

        def in_start(step, slot):
            @pl.when(active)
            def _():
                for peer in self._peers():
                    in_copy(step, slot, peer).start()
                in_copy(step, slot, None).start()

        def sh_copy(step, slot):
            return pltpu.make_async_copy(
                shared_hbm.at[pl.ds(step * r, r), pl.ds(c0, cols)],
                refs["sh_buf"].at[slot, :, pl.ds(0, cols)],
                refs["sh_sem"].at[slot],
            )

        def y_copy(step, slot):
            return pltpu.make_async_copy(
                refs["y_out"].at[slot, :, pl.ds(0, cols)],
                y_hbm.at[pl.ds(step * r, r), pl.ds(c0, cols)],
                refs["y_sem"].at[slot],
            )

        in_start(0, 0)
        if shared_hbm is not None:
            sh_copy(0, 0).start()
        for step in range(steps):
            slot = step % 2
            if step + 1 < steps:
                in_start(step + 1, 1 - slot)
                if shared_hbm is not None:
                    sh_copy(step + 1, 1 - slot).start()

            @pl.when(active)
            def _(step=step, slot=slot):
                for peer in self._peers():
                    in_copy(step, slot, peer).wait()
                in_copy(step, slot, None).wait()

            total = None
            for j in range(spec.ranks // 2):
                term = refs["in_v"][slot, j, :, pl.ds(0, nb)].astype(F32)
                total = term if total is None else total + term
            assert total is not None
            total = jnp.where(active, total, jnp.zeros_like(total))
            routed_rows = total.astype(BF16).reshape(r, cols)
            out = (routed_rows.astype(F32) * ROUTE_SCALE).astype(BF16)
            if shared_hbm is not None:
                sh_copy(step, slot).wait()
                out = (
                    out.astype(F32)
                    + refs["sh_buf"][slot, :, pl.ds(0, cols)].astype(F32)
                ).astype(BF16)
            if step >= 2:
                y_copy(step - 2, slot).wait()
            refs["y_out"][slot, :, pl.ds(0, cols)] = out
            y_copy(step, slot).start()
        for back in (2, 1):
            if steps >= back:
                y_copy(steps - back, (steps - back) % 2).wait()

    # -- the call ---------------------------------------------------------------------

    def init(self):
        """Once per kernel."""
        refs = self.refs
        refs["list_zero"][...] = jnp.zeros(refs["list_zero"].shape, I32)
        refs["tab_v"][...] = jnp.zeros(refs["tab_v"].shape, I32)

    def __call__(self, x_hbm, y_hbm, layer, valid, *, expert_layer=None):
        expert_layer = layer if expert_layer is None else expert_layer
        self._layer = expert_layer
        spec, refs = self.spec, self.refs
        sem = pltpu.get_barrier_semaphore()
        for offset in range(1, spec.ranks):
            pl.semaphore_signal(
                sem,
                1,
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        self._wipe_list().start()
        self._mask = self._active_mask(valid)
        scopes = spec.scoped_scratch()

        def front(**scoped):
            self.refs = {**refs, **scoped}
            self.route_and_quantize(x_hbm, layer, valid)
            pl.semaphore_wait(sem, spec.ranks - 1)
            steps = self.gather_start()
            self.build_list()
            self._tab.wait()
            self._gu_start(self.plan()[-1])
            # Under the all-gather: the shared expert and the rank lists' arrival.
            between = (lambda: self.shared_expert(x_hbm, layer),) if spec.shared else ()
            self.gather_finish(steps, between)
            self.finish_list()

        def back(**scoped):
            self.refs = {**refs, **scoped}
            self._back(y_hbm)

        pl.run_scoped(front, **scopes["front"])
        pl.run_scoped(back, **scopes["back"])
        self.refs = refs

    def _back(self, y_hbm):
        """The passes and the reduce-scatter (the ``back`` scratch in scope)."""
        spec, refs = self.spec, self.refs
        refs["stage"][...] = jnp.zeros(refs["stage"].shape, U32)
        bounds = self._bounds()
        npass = bounds[-1]
        rows = pltpu.make_async_copy(
            refs["xg"],
            refs["sums"].at[pl.ds(0, spec.window), pl.ds(0, spec.xg_rows)],
            refs["meta_sem"].at[0],
        )
        rows.start()
        rows.wait()
        for i, body in enumerate(spec.bodies):
            self._phase1(body, bounds[i], bounds[i + 1], npass)
        c = pltpu.make_async_copy(refs["ms_v"], refs["ms_s"], refs["meta_sem"].at[0])
        c.start()
        c.wait()
        shared = refs["shared_out"] if spec.shared else None
        c0, last = 0, (0, 0, 0)
        for idx, cols in enumerate(spec.sweeps):
            self._zero_sums()
            for j in range(spec.down_slots):

                @pl.when(j < npass)
                def _(j=j, c0=c0, cols=cols):
                    self._dn_copy(jnp.int32(j), c0, cols).start()

            for i, body in enumerate(spec.bodies):
                self._phase2(body, bounds[i], bounds[i + 1], npass, c0, cols)
            self._pack_send(idx, c0, cols)
            if idx > 0:
                self._close_sweep(*last, y_hbm, shared)
            last = (idx, c0, cols)
            c0 += cols
        self._close_sweep(*last, y_hbm, shared)

    def _close_sweep(self, idx: int, c0: int, cols: int, y_hbm, shared):
        self._arrive(idx, c0, cols)
        self._owner_sum(c0, cols, y_hbm, shared)
        self._finish_sends(idx, c0, cols)
