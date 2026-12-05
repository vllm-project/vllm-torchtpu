# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE sublayer of a prefill window as one call per layer (layout ``own``).

Rank ``r`` owns the window rows ``[r * own, (r + 1) * own)`` (``own = W / 8``)
and leaves their BF16 MoE output. The routed experts are the stock EP8 GMM
arrays read in place (``ExpertSpec`` ``u8`` words, ``blocked`` scales; rank
``r`` serves shard ``shard_of_rank[r]``: experts ``48 s .. 48 s + 47``). The
numerics are the stock prefill's (``fused_ep_w4a8`` v2 at prefill rows), so the routed
output is bit for bit that path's:

1. **Router** on own rows (the generic prefill form): ``bf16(x @ W)`` widened
   to FP32, ``sqrt(softplus)`` scores, top-6 of score + bias by repeated
   max-and-mask (lowest id on ties), weights the unbiased scores over their
   sum (the stock XLA sum order, a sublane sum of the 6 picks), unscaled. Rows
   outside every ``valid`` span (padding: after the last piece and between
   pieces) or without a finite logit route nowhere.
2. **Own route sort**: each own route's position in this rank's expert-major
   order (by global expert, then row), from per-expert counts and a row prefix
   (one MXU product per row tile); a scalar pass writes the sorted list,
   each entry a global row with its BF16 row maximum in the high half (the
   row's FP8 scale follows from it). The list and the 384 counts go to every
   rank (one small all-gather).
3. **Dispatch**: the rows quantized per row to FP8 (the stock BF16 form) in
   the stock ``[rows, 40, 128]`` row layout, all-gathered over the 2x2 chips
   (column halves along y then x, then the core pair, each core-pair copy
   started as soon as its rows are here).
4. **Visits**: one pass per (local expert, up to ``max(bodies)`` rows), local
   experts ascending; a pass gathers its rows by one DMA per row from the
   gathered rows (the sources' sorted lists name them) and runs the stock
   expert body (FP8 x FP4->FP8 per 512-row block, FP32 sums, the SwiGLU
   rounded to BF16, per-row FP8 intermediate, down, ``bf16(acc2 * mid
   scale)`` quantized per row to FP8: the stock wire). The expert weights
   stream through a ring that runs across passes.
5. **Push**: each pass's FP8 rows and scales go to their owners, one DMA per
   (pass, owner): an owner's routes of one expert are contiguous in its own
   sorted order, which is the layout of its receive buffer.
6. **Combine** at the owner: ``sum_k fp8 * (scale * weight)`` in slot order in
   FP32, to BF16 (the stock combine), times 1.5 in BF16 (the runner's routed
   scale), plus the shared expert's BF16 output when given.

Every rank signals the barrier semaphore to every peer on entry and waits for
theirs before its first remote write (after the router), so a call's
exchanges never overlap a peer's previous call.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    collectives,
    dense,
    layered,
    prefill_build,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed

from .common import dot_f32, round_up

BF16, F32, FP8, I32, U8 = (
    jnp.bfloat16,
    jnp.float32,
    jnp.float8_e4m3fn,
    jnp.int32,
    jnp.uint8,
)
LANES = 128
NEG = routed.NEG
FP8_MAX = routed.FP8_MAX
ROW_MASK = 0xFFFF  # sorted-list entries: the row in the low half
ROUTE_SCALE = 1.5
SLOTS = 8  # route lanes per row (6 picks, 2 unused)
COMBINE_ROWS = 16  # own rows per combine step
SHARED_COLS = 256  # shared gate (and up) columns per weight chunk
SHARED_OUT_COLS = 512  # shared down output columns per weight chunk
SWIGLU_LIMIT = 10.0
VMEM_LIMIT = 62 << 20


def xla_sigmoid(x):
    """XLA's logistic, ``1 / (1 + exp(-x))`` (Mosaic's ``jax.nn.sigmoid`` is a
    tanh form that rounds differently)."""
    return 1.0 / (1.0 + jnp.exp(-x))


def shared_swiglu(gate, up, sigmoid=xla_sigmoid):
    """The stock ``SiluAndMulWithClamp.forward_native`` (a torch graph, so
    XLA's ops) on BF16 halves: ``clamp(gate, max=10) * sigmoid(gate) *
    (clamp(up, -10, 10) + 0)``, each op rounded to BF16 (``sigmoid`` maps
    FP32 -> FP32)."""
    lim = jnp.asarray(SWIGLU_LIMIT, BF16)
    gate = jnp.minimum(gate, lim)
    up = jnp.clip(up, -lim, lim) + jnp.asarray(0.0, BF16)
    sig = sigmoid(gate.astype(F32)).astype(BF16)
    return (gate * sig) * up


def default_bodies(window: int) -> tuple[int, ...]:
    """Visit bodies by window (each set's unrolled code fits instruction memory)."""
    return (32, 64, 128) if window <= 2048 else (32, 128, 256)


@dataclasses.dataclass(frozen=True)
class PrefillMoESpec:
    """One prefill MoE site: a window of ``window`` rows over ``ranks`` ranks."""

    window: int
    hidden: int = 5120
    experts: int = 384
    topk: int = 6
    intermediate: int = 2560  # routed, padded
    logical: int = 2304  # routed, real
    ranks: int = 8
    # Visit body sizes (rows); a pass takes the smallest that holds its rows.
    # Empty: the window's default (:func:`default_bodies`). Every body is a
    # fully unrolled visit, so the set's total rows set the code size, which
    # must fit instruction memory.
    bodies: tuple[int, ...] = ()
    slots: int = 6  # expert ring chunks
    tile: int = 256  # own rows per router / quantization step (one padded product)
    shard_of_rank: tuple[int, ...] = ()
    # The shared expert, TP1 on own rows from full weights (the stock prefill's FP8
    # bridge: per-row FP8 by amax / 448 in FP32, BF16 outputs, the torch
    # SwiGLU order), in row chunks of ``shared_rows``.
    shared: bool = False
    shared_inter: int = 2304
    shared_rows: int = 512
    # The visit's 512-row blocks in rolled loops (far less code per body).
    rolled: bool = False

    def __post_init__(self):
        if not self.bodies:
            object.__setattr__(self, "bodies", default_bodies(self.window))
        if self.window % (self.ranks * 16):
            raise ValueError("the window must give every rank whole 16-row tiles")
        if self.window > ROW_MASK + 1:
            raise ValueError("sorted-list entries hold the row in 16 bits")
        if self.hidden % (2 * LANES) or self.experts % self.ranks:
            raise ValueError("hidden must split in two lane halves, experts by rank")
        if self.experts > 3 * LANES or self.topk > SLOTS:
            raise ValueError("at most 384 experts and 8 picks")
        if self.own % self.tile_rows or self.tile_rows % 16:
            raise ValueError("own rows must be whole 16-row router tiles")
        if self.shared and (
            self.shared_inter % SHARED_COLS
            or self.hidden % SHARED_OUT_COLS
            or self.own % self.shared_chunk_rows
        ):
            raise ValueError("shared expert: whole column chunks and row chunks")
        if any(b % 32 for b in self.bodies) or list(self.bodies) != sorted(self.bodies):
            raise ValueError("bodies: ascending multiples of 32 rows")
        if self.own % COMBINE_ROWS:
            raise ValueError(f"own rows must be whole {COMBINE_ROWS}-row combine steps")
        if self.shard_of_rank and sorted(self.shard_of_rank) != list(range(self.ranks)):
            raise ValueError("shard_of_rank must permute the ranks")

    @property
    def own(self) -> int:
        return self.window // self.ranks

    @property
    def tile_rows(self) -> int:
        return min(self.tile, self.own)

    @property
    def local_experts(self) -> int:
        return self.experts // self.ranks

    @property
    def lane_blocks(self) -> int:
        return self.hidden // LANES

    @property
    def xg_rows(self) -> int:
        """Lane tiles of one gathered row."""
        return self.lane_blocks

    @property
    def routes(self) -> int:
        """Own routes (rows x picks); the sorted list's index ``routes`` is the
        sink every route of a row that routes nowhere writes."""
        return self.own * self.topk

    @property
    def list_rows(self) -> int:
        return round_up(self.routes + 1, LANES) // LANES

    @property
    def expert_rows(self) -> int:
        return round_up(self.experts, LANES) // LANES

    @property
    def scale_rows(self) -> int:
        return round_up(self.own, LANES) // LANES

    @property
    def meta_rows(self) -> int:
        """Rows of one rank's exchanged table: the sorted list (entries
        ``row | amax``: the global window row in the low 16 bits, the FP32
        bits of the row's BF16 maximum in the high 16), the counts by
        expert."""
        return round_up(self.list_rows + self.expert_rows, 8)

    @property
    def counts_at(self) -> int:
        return self.list_rows

    @property
    def recv_rows(self) -> int:
        return round_up(self.routes + 1, 8)

    @property
    def max_body(self) -> int:
        return self.bodies[-1]

    @property
    def max_passes(self) -> int:
        """Passes a rank can run: every local expert once plus every
        ``max_body`` routes one more (a row routes to an expert at most once,
        so one rank serves at most ``window * topk`` routes)."""
        return self.local_experts + -(-self.window * self.topk // self.max_body) + 1

    def shard(self, rank: int) -> int:
        return self.shard_of_rank[rank] if self.shard_of_rank else rank

    def kernel_tiles(self) -> tuple[PrefillMoESpec, int]:
        """The spec of one kernel call and the calls over the window (each
        on its share of every rank's own rows, :func:`tile_spans`)."""
        return self, 1

    def rank_of_shard(self) -> tuple[int, ...]:
        inverse = [0] * self.ranks
        for r in range(self.ranks):
            inverse[self.shard(r)] = r
        return tuple(inverse)

    @property
    def stage_cap(self) -> int:
        """Staging table entries: every route a rank can serve."""
        return self.window * self.topk

    @property
    def shared_chunk_rows(self) -> int:
        return min(self.shared_rows, self.own)

    def expert_spec(self, rows: int | None = None) -> routed.ExpertSpec:
        return routed.ExpertSpec(
            layout="ep",
            rows=rows or self.max_body,
            hidden=self.hidden,
            intermediate=self.intermediate,
            logical=self.logical,
            experts=self.experts,
            ranks=self.ranks,
            slots=self.slots,
            fp8_wire=True,
            ep_words="u8",
            ep_scale_layout="blocked",
        )

    # -- arrays --------------------------------------------------------------

    def shapes(self, layers: int):
        """HBM arrays of one rank: the router (replicated, ``layers`` stacked),
        the routed experts (ONE layer's shape: the call takes one operand per
        expert layer, the stock per-layer arrays read in place), the shared
        expert (replicated, ``layers`` stacked)."""
        es = self.expert_spec()
        out: dict[str, tuple[tuple[int, ...], Any]] = {
            "router_w": ((layers, self.hidden, self.experts), BF16),
            "router_b": ((layers, 1, self.experts), F32),
        }
        for name, (shape, dtype) in es.shapes(1).items():
            out["x_" + name] = (shape[1:], dtype)
        if self.shared:
            h, si = self.hidden, self.shared_inter
            out["s_w13"] = ((layers, h, 2 * si), FP8)
            out["s_s13"] = ((layers, 1, 2 * si), F32)
            out["s_w2"] = ((layers, si, h), FP8)
            out["s_s2"] = ((layers, 1, h), F32)
        return out

    def workspace(self) -> dict[str, jax.ShapeDtypeStruct]:
        """Per-rank HBM workspace (the caller's buffers; the standalone
        wrapper makes them extra outputs)."""
        sds = jax.ShapeDtypeStruct
        return {
            "xg": sds((self.window, self.lane_blocks, LANES), FP8),
            "meta_all": sds((self.ranks, self.meta_rows, LANES), I32),
            "recv": sds((self.recv_rows, self.lane_blocks, LANES), FP8),
            "recv_s": sds((self.recv_rows, LANES), F32),
            "shared_out": sds((self.own if self.shared else 8, self.hidden), BF16),
        }

    def scratch(self) -> dict[str, Any]:
        t, h, e = self.tile_rows, self.hidden, self.experts
        b, lb = self.max_body, self.lane_blocks
        es = self.expert_spec()
        vmem, smem = pltpu.VMEM, pltpu.SMEM
        dma = pltpu.SemaphoreType.DMA
        out = {
            "x_buf": vmem((2, t, h), BF16),
            "router": vmem((h, e), BF16),
            "bias": vmem((1, e), F32),
            "logits": vmem((t, e), BF16),
            "q_buf": vmem((2, t, lb, LANES), FP8),
            "own_ids": vmem((self.own, LANES), I32),
            "own_w": vmem((self.own, LANES), F32),
            "pos_v": vmem((SLOTS, self.own), I32),
            "meta_v": vmem((self.meta_rows, LANES), I32),
            "own_entry_v": vmem((self.scale_rows, LANES), I32),
            "meta_all_v": vmem((self.ranks, self.meta_rows, LANES), I32),
            "base_v": vmem((self.ranks * self.expert_rows, LANES), I32),
            "stage": vmem((2, b, lb, LANES), FP8),
            "stage_s": vmem((2, b, LANES), F32),
            "out_q": vmem((2, b, lb, LANES), FP8),
            "out_s": vmem((2, b, LANES), F32),
            "rows_c": vmem((2, self.topk * COMBINE_ROWS, lb, LANES), FP8),
            "recv_sv": vmem((self.recv_rows, LANES), F32),
            "y_tile": vmem((COMBINE_ROWS, lb, LANES), BF16),
            "y_out": vmem((2, COMBINE_ROWS, h), BF16),
            "sh_buf": vmem((2, COMBINE_ROWS, h), BF16),
            "sh_sem": dma((3,)),
            "meta_s": smem((self.ranks * self.meta_rows, LANES), I32),
            "base_s": smem((self.ranks * self.expert_rows, LANES), I32),
            "pos_s": smem((SLOTS, self.own), I32),
            "olist_s": smem((self.list_rows, LANES), I32),
            "own_entry_s": smem((self.scale_rows, LANES), I32),
            "plan_s": smem((3, self.max_passes), I32),
            "seg_s": smem((3 * self.ranks, self.max_passes), I32),
            "state": smem((8,), I32),
            "x_sem": dma((2,)),
            "q_sem": dma((2,)),
            "w_sem": dma((2,)),
            "meta_sem": dma((4,)),
            "meta_send": dma((self.ranks,)),
            "meta_recv": dma((1,)),
            "ag_send": dma((3, 4)),
            "ag_recv": dma((3, 4)),
            "stage_sem": dma((2,)),
            "push_send": dma((2, 2)),
            "push_recv": dma((2,)),
            "comb_sem": dma((2,)),
            "y_sem": dma((2,)),
        }
        out |= {"e_" + k: v for k, v in es.scratch().items() if k != "acc2"}
        if 2 * self.intermediate < h:  # acc1 holds acc2 too
            out["e_acc1"] = vmem((b, h), F32)
        if self.shared:
            r, si = self.shared_chunk_rows, self.shared_inter
            out |= {
                "s_x": vmem((r, h), FP8),
                "s_xs": vmem((r, LANES), F32),
                "s_mid": vmem((r, si), BF16),
                "s_midq": vmem((r, si), FP8),
                "s_wgu": vmem((2, 2, h, SHARED_COLS), FP8),
                "s_sgu": vmem((2, 2, 1, SHARED_COLS), F32),
                "s_wd": vmem((2, si, SHARED_OUT_COLS), FP8),
                "s_sd": vmem((2, 1, SHARED_OUT_COLS), F32),
                "s_out": vmem((2, r, SHARED_OUT_COLS), BF16),
                "s_sem": dma((2, 4)),
                "s_out_sem": dma((2,)),
            }
        return out

    def build(self, weights: dict, refs: dict, rank) -> PrefillMoE:
        """The kernel of this spec over one rank's ``weights`` and ``refs``."""
        return PrefillMoE(self, weights, refs, rank)

    def vmem_bytes(self) -> int:
        total = 0
        for name, ref in self.scratch().items():
            if name.endswith(("_sem", "_send", "_recv")) or name.startswith(
                "e_ring_sem"
            ):
                continue
            if getattr(ref, "memory_space", None) == pltpu.SMEM:
                continue
            try:
                total += math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            except (AttributeError, TypeError):
                continue
        return total


# -- the router (the stock generic prefill form) -----------------------------


ROUTER_ROWS = 512  # LHS rows of the router product (one contraction pass)


def router_logits(x, w):
    """``bf16(x @ w)`` with the LHS zero-padded to :data:`ROUTER_ROWS` rows:
    one sequential pass over the contraction, the order of XLA's product at
    512, 4096 and 8192 rows (the stock prefill's compiled gate takes other orders at
    1024 and 2048 rows: a few BF16 logits per window differ there). A Mosaic
    BF16 product of 256 rows or fewer rounds some rows differently."""
    rows = x.shape[0]
    if rows < ROUTER_ROWS:
        x = jnp.concatenate([x, jnp.zeros((ROUTER_ROWS - rows, x.shape[1]), x.dtype)])
    return dot_f32(x, w)[:rows].astype(BF16)


def softplus(x):
    """``jax.nn.softplus`` (``logaddexp(x, 0)``) in its primitive ops."""
    amax = jnp.maximum(x, 0.0)
    delta = x - 0.0
    return jnp.where(
        jnp.isnan(delta), x + 0.0, amax + jnp.log1p(jnp.exp(-jnp.abs(delta)))
    )


def in_spans(row, spans):
    """Whether each window row of ``row`` is in one of the ``spans`` (int32
    ``[2 n]``: ``n`` pairs ``[first, end)``; a pair of equal numbers is none)."""
    live = jnp.zeros(row.shape, bool)
    for j in range(spans.shape[0] // 2):
        live |= (row >= spans[2 * j]) & (row < spans[2 * j + 1])
    return live


def select_routes(logits, bias, valid, topk: int = 6):
    """Config A's generic prefill router on FP32 ``logits`` [rows, E] (BF16
    values) and ``bias`` [1, E]; ``valid`` [rows, 1] bool. Returns the
    transposed tables (weights [8, rows] FP32 unscaled, ids [8, rows] int32):
    slot ``k`` in row ``k``, slots past ``topk`` weight 0 and id ``E``; rows
    that route nowhere weight 0 and id ``E`` in every slot."""
    rows, n = logits.shape
    scores = jnp.sqrt(softplus(logits))
    x = scores + bias
    x = jnp.where(jnp.isnan(x), NEG, x)
    lane = lax.broadcasted_iota(I32, x.shape, 1)
    tlane = lax.broadcasted_iota(I32, (rows, LANES), 1)
    wtab = jnp.zeros((rows, LANES), F32)
    itab = jnp.full((rows, LANES), n, I32)
    for k in range(topk):
        top = jnp.max(x, axis=1, keepdims=True)
        index = jnp.min(jnp.where(x == top, lane, n - 1), axis=1, keepdims=True)
        picked = lane == index
        weight = jnp.sum(jnp.where(picked, scores, 0.0), axis=1, keepdims=True)
        wtab = jnp.where(tlane == k, weight, wtab)
        itab = jnp.where(tlane == k, index, itab)
        x = jnp.where(picked, NEG, x)
    routes = (
        jnp.max(jnp.where(jnp.isfinite(scores), 1, 0), axis=1, keepdims=True) > 0
    ) & (jnp.max(jnp.where(jnp.isfinite(logits), 1, 0), axis=1, keepdims=True) > 0)
    routes = routes & valid
    wt = wtab.T[:SLOTS]  # [8, rows]: the stock sums the picks along sublanes
    it = itab.T[:SLOTS]
    ok = jnp.broadcast_to(routes.astype(I32), (rows, LANES)).T[:SLOTS] > 0
    denom = jnp.maximum(jnp.sum(wt, axis=0, keepdims=True), 1e-20)
    wt = wt / jnp.where(ok, denom, 1.0)
    return jnp.where(ok, wt, 0.0), jnp.where(ok, it, n)


def _lanes_to_rows(row, rows: int):
    """[1, rows * 128] -> [rows, 128] (lane blocks stacked)."""
    return jnp.concatenate(
        [row[:, j * LANES : (j + 1) * LANES] for j in range(rows)], axis=0
    )


def _rows_to_lanes(block):
    """[rows, 128] -> [1, rows * 128]."""
    return jnp.concatenate([block[j : j + 1] for j in range(block.shape[0])], axis=1)


def exclusive_prefix(counts):
    """Exclusive prefix sum along lanes of non-negative integer counts (FP32
    [m, width], each < 65536), exact: two BF16 MXU products of their bytes."""
    width = counts.shape[1]
    upper = (
        lax.broadcasted_iota(I32, (width, width), 0)
        < lax.broadcasted_iota(I32, (width, width), 1)
    ).astype(BF16)
    c = counts.astype(I32)
    hi = (c // 256).astype(F32).astype(BF16)
    lo = (c % 256).astype(F32).astype(BF16)
    return dot_f32(hi, upper) * 256.0 + dot_f32(lo, upper)


def live_columns(es: routed.ExpertSpec, chunk: int = 1024):
    """Gate/up column chunks [c0, c1) of a ``2 * intermediate``-wide product
    that hold real columns: the gate's and the up's first ``logical`` (the
    padding to ``intermediate`` is zero in the stock arrays and never read),
    each a multiple of 256 columns (an N = 384 product rounds differently)."""
    live = min(es.intermediate, -(-es.logical // 256) * 256)
    out = []
    for base in (0, es.intermediate):
        for c0 in range(0, live, chunk):
            out.append((base + c0, base + min(c0 + chunk, live)))
    return out


# -- the kernel -----------------------------------------------------------------


class PrefillMoE:
    """The prefill MoE of ``spec`` over HBM ``weights`` (names of
    :meth:`PrefillMoESpec.shapes`) and scratch ``refs`` (VMEM/SMEM
    :meth:`PrefillMoESpec.scratch` and HBM :meth:`PrefillMoESpec.hbm_scratch`).
    """

    def __init__(self, spec: PrefillMoESpec, weights: dict, refs: dict, rank):
        self.spec, self.weights, self.refs, self.rank = spec, weights, refs, rank
        self.shard = (
            rank if not spec.shard_of_rank else _select_static(spec.shard_of_rank, rank)
        )
        self.rank_of_shard = spec.rank_of_shard()
        self.ex = {
            b: routed.RoutedExperts(
                spec.expert_spec(b), self._expert_weights(), self._expert_refs(b), rank
            )
            for b in spec.bodies
        }

    def _expert_weights(self):
        return {k[2:]: v for k, v in self.weights.items() if k.startswith("x_")}

    def _expert_refs(self, rows: int) -> dict:
        es = self.spec.expert_spec(rows)
        refs = {k[2:]: v for k, v in self.refs.items() if k.startswith("e_")}
        out = dict(refs)
        out["lhs"] = refs["lhs"].at[pl.ds(0, es.lhs_rows)]
        out["mid"] = refs["mid"].at[pl.ds(0, es.mid_rows)]
        out["acc1"] = refs["acc1"].at[pl.ds(0, rows)]
        # The down product's accumulator reuses the gate/up one: acc1 is dead
        # once the intermediate is quantized into ``mid``.
        out["acc2"] = refs["acc1"].at[pl.ds(0, rows), pl.ds(0, self.spec.hidden)]
        return out

    # -- phase 1: router, row quantization, own sort ------------------------------

    def _x_copy(self, x_hbm, i, slot):
        t = self.spec.tile_rows
        return pltpu.make_async_copy(
            x_hbm.at[pl.ds(i * t, t)],
            self.refs["x_buf"].at[slot],
            self.refs["x_sem"].at[slot],
        )

    def _q_copy(self, i, slot):
        spec, t = self.spec, self.spec.tile_rows
        start = self.rank * spec.own + i * t
        return pltpu.make_async_copy(
            self.refs["q_buf"].at[slot],
            self.refs["xg"].at[pl.ds(start, t)],
            self.refs["q_sem"].at[slot],
        )

    def _row_words(self, q):
        """FP8 rows ``[t, H]`` in the layout of the gathered rows."""
        return q.reshape(q.shape[0], self.spec.lane_blocks, LANES)

    def _router_copies(self, layer):
        w = self.weights
        return (
            pltpu.make_async_copy(
                w["router_w"].at[layer], self.refs["router"], self.refs["w_sem"].at[0]
            ),
            pltpu.make_async_copy(
                w["router_b"].at[layer], self.refs["bias"], self.refs["w_sem"].at[1]
            ),
        )

    def route_and_quantize(self, x_hbm, layer, valid):
        """Router, row quantization (into this rank's stripe of the gathered
        rows), own tables; returns nothing."""
        spec, refs = self.spec, self.refs
        t, n_tiles = spec.tile_rows, spec.own // spec.tile_rows
        for copy in self._router_copies(layer):
            copy.start()
        self._x_copy(x_hbm, 0, 0).start()
        for copy in self._router_copies(layer):
            copy.wait()
        entries = []
        for i in range(n_tiles):  # static: a few tiles of own rows
            slot = i % 2
            self._x_copy(x_hbm, i, slot).wait()
            if i + 1 < n_tiles:
                self._x_copy(x_hbm, i + 1, 1 - slot).start()
            x = refs["x_buf"][slot]
            refs["logits"][...] = router_logits(x, refs["router"][...])
            logits = refs["logits"][...].astype(F32)
            row = lax.broadcasted_iota(I32, (t, 1), 0) + (self.rank * spec.own + i * t)
            wt, it = select_routes(
                logits, refs["bias"][...], in_spans(row, valid), spec.topk
            )
            refs["own_w"][pl.ds(i * t, t)] = jnp.concatenate(
                [wt, jnp.zeros((LANES - SLOTS, t), F32)], axis=0
            ).T
            refs["own_ids"][pl.ds(i * t, t)] = jnp.concatenate(
                [it, jnp.full((LANES - SLOTS, t), spec.experts, I32)], axis=0
            ).T
            q, _ = routed.rowquant_fp8(x)
            if i >= 2:
                self._q_copy(i - 2, slot).wait()
            refs["q_buf"][slot] = self._row_words(q)
            self._q_copy(i, slot).start()
            # The sorted list's entry of each row: the row's BF16 maximum (the
            # quantization's, exact in the high half of its FP32 bits) | row.
            amax = jnp.max(jnp.abs(x.astype(BF16)), axis=-1, keepdims=True)
            entry = lax.bitcast_convert_type(amax.astype(F32), I32) | row
            entries.append(jnp.broadcast_to(entry, (t, LANES)).T[0:1])  # [1, t]
        for i in range(max(0, n_tiles - 2), n_tiles):
            self._q_copy(i, i % 2).wait()
        own_entries = (
            jnp.concatenate(entries, axis=1) if len(entries) > 1 else entries[0]
        )
        pad = spec.scale_rows * LANES - spec.own
        if pad:
            own_entries = jnp.concatenate(
                [own_entries, jnp.zeros((1, pad), I32)], axis=1
            )
        refs["own_entry_v"][...] = _lanes_to_rows(own_entries, spec.scale_rows)

    def sort_own(self):
        """Positions of the own routes in this rank's expert-major order
        (``pos_s`` [8, own], the sink for routes nowhere) and the sorted list
        (``olist_s``); the counts by expert into the exchanged table."""
        spec, refs = self.spec, self.refs
        t, n_tiles = spec.tile_rows, spec.own // spec.tile_rows
        width = spec.expert_rows * LANES
        elane = lax.broadcasted_iota(I32, (t, width), 1)

        def onehot(i):
            ids = refs["own_ids"][pl.ds(i * t, t)]
            oh = jnp.zeros((t, width), F32)
            for k in range(spec.topk):
                oh = oh + jnp.where(elane == ids[:, k : k + 1], 1.0, 0.0)
            return ids, oh

        counts = jnp.zeros((1, width), F32)
        for i in range(n_tiles):
            counts = counts + jnp.sum(onehot(i)[1], axis=0, keepdims=True)
        base = exclusive_prefix(counts)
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
                    p = jnp.where(e < spec.experts, p.astype(I32), spec.routes)
                else:
                    p = jnp.full((t, 1), spec.routes, I32)
                cols.append(jnp.broadcast_to(p, (t, LANES)).T[0:1])
            refs["pos_v"][:, pl.ds(i * t, t)] = jnp.concatenate(cols, axis=0)
        refs["meta_v"][pl.ds(spec.counts_at, spec.expert_rows)] = _lanes_to_rows(
            counts.astype(I32), spec.expert_rows
        )
        sem = refs["meta_sem"]
        copies = [
            pltpu.make_async_copy(refs["pos_v"], refs["pos_s"], sem.at[0]),
            pltpu.make_async_copy(refs["own_entry_v"], refs["own_entry_s"], sem.at[1]),
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        pos, olist, own_entry = refs["pos_s"], refs["olist_s"], refs["own_entry_s"]

        @pl.loop(0, spec.own // 4)
        def _(j):  # every load of the step before its stores
            rows = [4 * j + u for u in range(4)]
            entries = [own_entry[r // LANES, r % LANES] for r in rows]
            targets = [[pos[k, r] for k in range(spec.topk)] for r in rows]
            for entry, row_targets in zip(entries, targets):
                for p in row_targets:
                    olist[p // LANES, p % LANES] = entry

    # -- phase 2: exchanges --------------------------------------------------------

    def exchange_meta(self):
        """This rank's table (sorted list, counts, scales) to every rank;
        then every rank's table in SMEM and the base offsets by expert."""
        spec, refs = self.spec, self.refs
        mine = refs["meta_all"].at[self.rank]
        sem = refs["meta_sem"]
        lr, rest = spec.list_rows, spec.meta_rows - spec.counts_at
        copies = [
            pltpu.make_async_copy(refs["olist_s"], mine.at[pl.ds(0, lr)], sem.at[1]),
            pltpu.make_async_copy(
                refs["meta_v"].at[pl.ds(spec.counts_at, rest)],
                mine.at[pl.ds(spec.counts_at, rest)],
                sem.at[3],
            ),
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        sends = []
        for offset in range(1, spec.ranks):
            peer = lax.rem(self.rank + offset, spec.ranks)
            copy = pltpu.make_async_remote_copy(
                src_ref=mine,
                dst_ref=mine,
                send_sem=refs["meta_send"].at[offset],
                recv_sem=refs["meta_recv"].at[0],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            sends.append(copy)
        for copy in sends:
            copy.wait_send()
        for _ in range(1, spec.ranks):
            pltpu.make_async_copy(mine, mine, refs["meta_recv"].at[0]).wait()
        copies = [
            pltpu.make_async_copy(
                refs["meta_all"].at[r],
                refs["meta_s"].at[pl.ds(r * spec.meta_rows, spec.meta_rows)],
                sem.at[3],
            )
            for r in range(spec.ranks)
        ]
        copies.append(
            pltpu.make_async_copy(refs["meta_all"], refs["meta_all_v"], sem.at[2])
        )
        for copy in copies:
            copy.start()
        copies[-1].wait()
        er = spec.expert_rows
        counts = jnp.concatenate(
            [
                _rows_to_lanes(refs["meta_all_v"][r, pl.ds(spec.counts_at, er)])
                for r in range(spec.ranks)
            ],
            axis=0,
        )
        base = exclusive_prefix(counts.astype(F32)).astype(I32)
        refs["base_v"][...] = jnp.concatenate(
            [_lanes_to_rows(base[r : r + 1], er) for r in range(spec.ranks)], axis=0
        )
        copy = pltpu.make_async_copy(refs["base_v"], refs["base_s"], sem.at[2])
        copy.start()
        for c in copies[:-1]:
            c.wait()
        copy.wait()

    def _count(self, r, e_global):
        spec = self.spec
        return self.refs["meta_s"][
            r * spec.meta_rows + spec.counts_at + e_global // LANES, e_global % LANES
        ]

    def _base(self, r, e_global):
        spec = self.spec
        return self.refs["base_s"][
            r * spec.expert_rows + e_global // LANES, e_global % LANES
        ]

    def _entry(self, r, i):
        spec = self.spec
        return self.refs["meta_s"][r * spec.meta_rows + i // LANES, i % LANES]

    def _ag_copy(self, owner, h, step, index, offset):
        spec, refs = self.spec, self.refs
        own, half = spec.own, spec.xg_rows // 2
        block = refs["xg"].at[pl.ds(owner * own, own), pl.ds(h * half, half)]
        return pltpu.make_async_remote_copy(
            src_ref=block,
            dst_ref=block,
            send_sem=refs["ag_send"].at[step, index],
            recv_sem=refs["ag_recv"].at[step, index],
            device_id=(self.rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _ag_steps(self):
        """The row all-gather's copies by step: column half 0 along y then x,
        half 1 along x then y (each chip link carries the same bytes), then
        the core pair. Owner ``o`` = 2 * chip + core holds rows ``o * own``."""
        core, chip = self.rank % 2, self.rank // 2
        cx, cy = chip % 2, chip // 2

        def owner(ch):
            return 2 * ch + core

        step0 = [
            self._ag_copy(self.rank, 0, 0, 0, 4),  # half 0 to the y neighbour
            self._ag_copy(self.rank, 1, 0, 1, 2),  # half 1 to the x neighbour
        ]
        step1 = []
        for k in range(2):
            # half 0: chips (x0, k) to the x neighbour; half 1: (k, y0) to y
            step1.append(self._ag_copy(owner(cx + 2 * k), 0, 1, k, 2))
            step1.append(self._ag_copy(owner(k + 2 * cy), 1, 1, 2 + k, 4))
        step2 = [
            self._ag_copy(owner(q), h, 2, 2 * (q % 2) + h, 1)
            for q in range(4)
            for h in range(2)
        ]
        return step0, step1, step2

    def _core_pair_copies(self, steps, phase: int):
        """Start the core-pair copies whose rows are here by ``phase``: 0 the
        own stripe, 1 the halves of step 0, 2 those of step 1."""
        chip = self.rank // 2
        for q in range(4):
            for h in range(2):
                c = steps[2][2 * q + h]
                if phase == 0:
                    ready = chip == q
                elif phase == 1:
                    ready = ((q == chip ^ 2) & (h == 0)) | ((q == chip ^ 1) & (h == 1))
                else:
                    ready = ((q == chip ^ 1) & (h == 0)) | ((q == chip ^ 2) & (h == 1))
                    ready = ready | (q == chip ^ 3)

                @pl.when(ready)
                def _(c=c):
                    c.start()

    def gather_start(self):
        """Every rank's FP8 rows into ``xg``: the first step's copies."""
        steps = self._ag_steps()
        for c in steps[0]:
            c.start()
        self._core_pair_copies(steps, 0)
        return steps

    def gather_finish(self, steps, between=()):
        """The rest of the all-gather (``between`` runs after the second
        step's copies are issued; each core-pair copy starts once its rows
        are here); returns when every copy landed."""
        step0, step1, step2 = steps
        for c in step0:
            c.wait_recv()
        for c in step1:
            c.start()
        if step2:
            self._core_pair_copies(steps, 1)
        for work in between:
            work()
        for c in step1:
            c.wait_recv()
        if step2:
            self._core_pair_copies(steps, 2)
        for c in step2:
            c.wait_recv()
        for c in (*step0, *step1, *step2):
            c.wait_send()

    # -- the shared expert (TP1, own rows) ---------------------------------------------

    def _shared_gu_ref(self, slot: int, half: int):
        """FP8 [H, SHARED_COLS]: one gate or up weight chunk."""
        return self.refs["s_wgu"].at[slot, half]

    def _shared_down_ref(self, slot: int):
        """FP8 [shared_inter, SHARED_OUT_COLS]: one down weight chunk."""
        return self.refs["s_wd"].at[slot]

    def _shared_gu_copies(self, layer, j, slot):
        w, refs = self.weights, self.refs
        si, c = self.spec.shared_inter, SHARED_COLS
        out = []
        for half, start in enumerate((j * c, si + j * c)):
            out.append(
                pltpu.make_async_copy(
                    w["s_w13"].at[layer, :, pl.ds(start, c)],
                    self._shared_gu_ref(slot, half),
                    refs["s_sem"].at[slot, half],
                )
            )
            out.append(
                pltpu.make_async_copy(
                    w["s_s13"].at[layer, :, pl.ds(start, c)],
                    refs["s_sgu"].at[slot, half],
                    refs["s_sem"].at[slot, 2 + half],
                )
            )
        return out

    def _shared_down_copies(self, layer, c, slot):
        w, refs = self.weights, self.refs
        n = SHARED_OUT_COLS
        return [
            pltpu.make_async_copy(
                w["s_w2"].at[layer, :, pl.ds(c * n, n)],
                self._shared_down_ref(slot),
                refs["s_sem"].at[slot, 0],
            ),
            pltpu.make_async_copy(
                w["s_s2"].at[layer, :, pl.ds(c * n, n)],
                refs["s_sd"].at[slot],
                refs["s_sem"].at[slot, 1],
            ),
        ]

    def shared_expert(self, x_hbm, layer):
        """Config A's shared expert on own rows into ``shared_out`` (BF16):
        per-row FP8 by amax / 448 in FP32, ``bf16((acc * x_scale) *
        w_scale)``, the torch SwiGLU (BF16 clamps, BF16 sigmoid and
        products), the same bridge for the down product."""
        spec, refs = self.spec, self.refs
        rows, si = spec.shared_chunk_rows, spec.shared_inter
        t = min(spec.tile_rows, rows)
        n_gu = si // SHARED_COLS
        n_dn = spec.hidden // SHARED_OUT_COLS
        out_copies = []
        for rc in range(spec.own // rows):
            # Quantize this chunk's rows (row tiles through x_buf).
            for i in range(rows // t):
                row0 = rc * rows + i * t
                c = pltpu.make_async_copy(
                    x_hbm.at[pl.ds(row0, t)],
                    refs["x_buf"].at[0, pl.ds(0, t)],
                    refs["x_sem"].at[0],
                )
                c.start()
                c.wait()
                q, scale = dense.quantize_rows(refs["x_buf"][0, pl.ds(0, t)], "divide")
                refs["s_x"][pl.ds(i * t, t)] = q
                refs["s_xs"][pl.ds(i * t, t)] = jnp.broadcast_to(scale, (t, LANES))
            xs = refs["s_xs"][:, 0:1]
            for copy in self._shared_gu_copies(layer, 0, 0):
                copy.start()
            for j in range(n_gu):
                slot = j % 2
                for copy in self._shared_gu_copies(layer, j, slot):
                    copy.wait()
                if j + 1 < n_gu:
                    for copy in self._shared_gu_copies(layer, j + 1, 1 - slot):
                        copy.start()
                else:
                    for copy in self._shared_down_copies(layer, 0, 0):
                        copy.start()
                halves = []
                for half in range(2):
                    acc = dot_f32(
                        refs["s_x"][...], self._shared_gu_ref(slot, half)[...]
                    )
                    halves.append(((acc * xs) * refs["s_sgu"][slot, half]).astype(BF16))
                refs["s_mid"][:, pl.ds(j * SHARED_COLS, SHARED_COLS)] = shared_swiglu(
                    *halves
                )
            hq, hs = dense.quantize_rows(refs["s_mid"][...], "divide")
            refs["s_midq"][...] = hq
            for c in range(n_dn):
                slot = c % 2
                for copy in self._shared_down_copies(layer, c, slot):
                    copy.wait()
                if c + 1 < n_dn:
                    for copy in self._shared_down_copies(layer, c + 1, 1 - slot):
                        copy.start()
                acc = dot_f32(refs["s_midq"][...], self._shared_down_ref(slot)[...])
                if len(out_copies) >= 2:
                    out_copies[-2].wait()
                refs["s_out"][slot] = ((acc * hs) * refs["s_sd"][slot]).astype(BF16)
                copy = pltpu.make_async_copy(
                    refs["s_out"].at[slot],
                    refs["shared_out"].at[
                        pl.ds(rc * rows, rows),
                        pl.ds(c * SHARED_OUT_COLS, SHARED_OUT_COLS),
                    ],
                    refs["s_out_sem"].at[slot],
                )
                copy.start()
                out_copies.append(copy)
        for copy in out_copies[-2:]:
            copy.wait()

    # -- phase 3: visits -------------------------------------------------------------

    def plan(self):
        """Passes (local expert ascending, ``max_body`` rows at most); returns
        their count."""
        spec, refs = self.spec, self.refs
        plan, state = refs["plan_s"], refs["state"]
        state[0] = jnp.int32(0)
        first = self.shard * spec.local_experts

        @pl.loop(0, spec.local_experts)
        def _(e):
            n = jnp.int32(0)
            for r in range(spec.ranks):
                n = n + self._count(r, first + e)

            @pl.loop(0, (n + spec.max_body - 1) // spec.max_body)
            def _(p):
                g = state[0]
                plan[0, g] = e
                plan[1, g] = p * spec.max_body
                plan[2, g] = jnp.minimum(spec.max_body, n - p * spec.max_body)
                state[0] = g + 1

        return state[0]

    def _stage_copy(self, src_row, par, i):
        return pltpu.make_async_copy(
            self.refs["xg"].at[src_row],
            self.refs["stage"].at[par, i],
            self.refs["stage_sem"].at[par],
        )

    def _stage_rows(self, par, r, first, rows):
        """Pass rows ``rows``: entries ``first + i`` of source ``r``'s sorted
        list: their row copies and their row maxima (splat stores). The
        entries are read before any copy or store is issued."""
        refs = self.refs
        entries = [self._entry(r, first + i) for i in rows]
        for i, entry in zip(rows, entries):
            self._stage_copy(entry & ROW_MASK, par, i).start()
        for i, entry in zip(rows, entries):
            amax = lax.bitcast_convert_type(entry & ~ROW_MASK, F32)
            refs["stage_s"][par, pl.ds(i, 1), :] = jnp.full((1, LANES), amax, F32)

    def stage(self, g, par):
        """Issue pass ``g``'s row copies into ``stage[par]``, write its row
        scales (eight rows per loop step) and its segments (per source rank:
        first pass row, count, destination position at that owner)."""
        spec, refs = self.spec, self.refs
        plan, seg = refs["plan_s"], refs["seg_s"]
        e, start, n = plan[0, g], plan[1, g], plan[2, g]
        eg = self.shard * spec.local_experts + e
        cum = jnp.int32(0)
        for r in range(spec.ranks):
            c = self._count(r, eg)
            off = self._base(r, eg)
            lo = jnp.maximum(start, cum)
            hi = jnp.minimum(start + n, cum + c)
            cnt = jnp.maximum(hi - lo, 0)
            seg[3 * r, g] = lo - start
            seg[3 * r + 1, g] = cnt
            seg[3 * r + 2, g] = off + lo - cum
            # pass row (lo - start + j) <- list entry (off + lo - cum + j)
            row0 = lo - start
            first = off + lo - cum - row0

            @pl.loop(0, cnt // 8)
            def _(j, r=r, row0=row0, first=first):
                self._stage_rows(par, r, first, [row0 + j * 8 + u for u in range(8)])

            @pl.loop(cnt // 8 * 8, cnt)
            def _(j, r=r, row0=row0, first=first):
                self._stage_rows(par, r, first, [row0 + j])

            cum = cum + c

    def wait_stage(self, g, par):
        """Pass ``g``'s rows have landed (one byte-counted wait)."""
        refs = self.refs
        n = refs["plan_s"][2, g]
        pltpu.make_async_copy(
            refs["xg"].at[pl.ds(0, n)],
            refs["stage"].at[par, pl.ds(0, n)],
            refs["stage_sem"].at[par],
        ).wait()

    def _visit(self, body: int, g, par, layer, last):
        """Pass ``g`` (rows staged in ``stage[par]``) through the stock expert
        body; its FP8 wire rows and scales into ``out_q[par]`` /
        ``out_s[par]``."""
        spec, refs = self.spec, self.refs
        ex = self.ex[body]
        es = ex.spec
        lb = spec.lane_blocks
        plan = refs["plan_s"]

        def expert_of(gg):
            return plan[0, gg]

        def layer_of(gg):
            return layer

        lhs = ex.refs["lhs"]
        lhs[pl.ds(0, body)] = refs["stage"][par, pl.ds(0, body)].reshape(
            body, spec.hidden
        )
        if es.lhs_rows > body:
            lhs[pl.ds(body, es.lhs_rows - body)] = jnp.zeros(
                (es.lhs_rows - body, spec.hidden), FP8
            )
        # The rows' FP8 scales from their BF16 maxima (experts.rowquant_fp8).
        scale = refs["stage_s"][par, pl.ds(0, body), 0:1] / FP8_MAX
        row_scale = jnp.where(jnp.isfinite(scale) & (scale > 0), scale, 0.0)
        gl = g
        parity = lax.rem(gl, 2)
        e = expert_of(gl)
        scale_copies = ex._ep_scales(layer, e, parity)

        def words(chunk):
            slot = lax.rem(gl * es.chunks + chunk, es.slots)
            ex._ep_chunk(layer, e, chunk, slot).wait()
            if chunk == 0:
                for copy in scale_copies:
                    copy.wait()
            return ex.refs["ring"].at[slot]

        if spec.rolled:
            self._products_rolled(ex, body, gl, parity, layer, e, last, row_scale)
        else:
            self._products(ex, body, gl, parity, layer, e, last, row_scale, words)
        down = (ex.refs["acc2"][...] * self._mid_scale).astype(BF16)
        q, s = routed.rowquant_fp8(down)
        refs["out_q"][par, pl.ds(0, body)] = q.reshape(body, lb, LANES)
        refs["out_s"][par, pl.ds(0, body)] = jnp.broadcast_to(s, (body, LANES))

    def _products(self, ex, body, g, parity, layer, e, last, row_scale, words):
        """Gate/up, the intermediate and down of one pass, each 512-row block
        widened right before its dots (the decode visit's order)."""
        es, spec = ex.spec, self.spec
        acc1, acc2 = ex.refs["acc1"], ex.refs["acc2"]
        plan = self.refs["plan_s"]

        def expert_of(gg):
            return plan[0, gg]

        def layer_of(gg):
            return layer

        lhs = ex.refs["lhs"]
        for b in range(es.gate_up_blocks):
            blk = words(b)
            for c0, c1 in live_columns(es):
                columns = slice(c0, c1)
                w = ex._weights(blk, routed.BLOCK, columns)
                s = ex._scale(ex.refs["w1s"], parity, b, columns)
                part = (
                    dot_f32(lhs[:, b * routed.BLOCK : (b + 1) * routed.BLOCK], w)[:body]
                    * s
                )
                if b == 0:
                    acc1[:, columns] = part
                else:
                    acc1[:, columns] += part
            ex._refill_ep(g, b, last, expert_of, layer_of)
        self._mid_scale = ex._ep_intermediate(row_scale)
        for b in range(es.down_blocks):
            chunk = es.gate_up_blocks + b
            blk = words(chunk)
            active = min(routed.BLOCK, es.logical - b * routed.BLOCK)
            w = ex._weights(blk, active, slice(0, spec.hidden))
            mid = ex.refs["mid"][:, b * routed.BLOCK : b * routed.BLOCK + active]
            s = ex._scale(ex.refs["w2s"], parity, b, slice(None))
            part = dot_f32(mid, w)[:body] * s
            if b == 0:
                acc2[...] = part
            else:
                acc2[...] += part
            ex._refill_ep(g, chunk, last, expert_of, layer_of)

    def _ring_copy(self, ex, layer, e, chunk, slot, down: bool):
        """Ring copy of chunk ``chunk`` (traced) of expert ``e``: a gate/up or
        a down block (both [word_rows, 5120] u8, so any one waits for any)."""
        es, w = ex.spec, self.weights
        rows = es.word_rows
        if down:
            family, start, width = (
                w["x_w2"],
                (chunk - es.gate_up_blocks) * rows,
                es.hidden,
            )
        else:
            family, start, width = w["x_w13"], chunk * rows, 2 * es.intermediate
        return layered.copy(
            family,
            layer,
            (e, pl.ds(start, rows)),
            ex.refs["ring"].at[slot, :, pl.ds(0, width)],
            ex.refs["ring_sem"].at[slot],
        )

    def _products_rolled(self, ex, body, g, parity, layer, e, last, row_scale):
        """As :meth:`_products` with the 512-row blocks in rolled loops (the
        first gate/up block and the last, partial, down block peeled): the
        same sums in the same order, a tenth of the code."""
        es, spec = ex.spec, self.spec
        acc1, acc2, lhs = ex.refs["acc1"], ex.refs["acc2"], ex.refs["lhs"]
        plan = self.refs["plan_s"]
        n_gu, n_dn, chunks = es.gate_up_blocks, es.down_blocks, es.chunks
        block = routed.BLOCK

        def slot_of(gg, chunk):
            return lax.rem(gg * chunks + chunk, es.slots)

        def wait(chunk, down: bool):
            self._ring_copy(ex, layer, e, chunk, slot_of(g, chunk), down).wait()

        def refill(chunk):
            ahead = chunk + es.slots
            nxt = ahead >= chunks
            visit = jnp.where(nxt, g + 1, g)
            target = jnp.where(nxt, ahead - chunks, ahead)

            @pl.when(visit < last)
            def _():
                ve = plan[0, visit]
                slot = slot_of(visit, target)

                @pl.when(target < n_gu)
                def _():
                    self._ring_copy(ex, layer, ve, target, slot, False).start()

                @pl.when(target >= n_gu)
                def _():
                    self._ring_copy(ex, layer, ve, target, slot, True).start()

                @pl.when(target == 0)
                def _():
                    for copy in ex._ep_scales(layer, ve, lax.rem(visit, 2)):
                        copy.start()

        def gate_up(b, first: bool):
            blk = ex.refs["ring"].at[slot_of(g, b)]
            for c0, c1 in live_columns(es):
                columns = slice(c0, c1)
                w = ex._weights(blk, block, columns)
                s = ex._scale(ex.refs["w1s"], parity, b, columns)
                part = dot_f32(lhs[:, pl.ds(b * block, block)], w)[:body] * s
                if first:
                    acc1[:, columns] = part
                else:
                    acc1[:, columns] += part

        def down(b, active: int, first: bool):
            chunk = n_gu + b
            blk = ex.refs["ring"].at[slot_of(g, chunk)]
            w = ex._weights(blk, active, slice(0, spec.hidden))
            mid = ex.refs["mid"][:, pl.ds(b * block, active)]
            s = ex._scale(ex.refs["w2s"], parity, b, slice(None))
            part = dot_f32(mid, w)[:body] * s
            if first:
                acc2[...] = part
            else:
                acc2[...] += part

        wait(0, False)
        for copy in ex._ep_scales(layer, e, parity):
            copy.wait()
        gate_up(0, True)
        refill(0)

        @pl.loop(1, n_gu)
        def _(b):
            wait(b, False)
            gate_up(b, False)
            refill(b)

        self._mid_scale = ex._ep_intermediate(row_scale)
        last_active = es.logical - (n_dn - 1) * block
        wait(n_gu, True)
        down(0, block if n_dn > 1 else last_active, True)
        refill(n_gu)
        if n_dn > 2:

            @pl.loop(1, n_dn - 1)
            def _(b):
                wait(n_gu + b, True)
                down(b, block, False)
                refill(n_gu + b)

        if n_dn > 1:
            wait(n_gu + n_dn - 1, True)
            down(n_dn - 1, last_active, False)
            refill(n_gu + n_dn - 1)

    def _push(self, g, start: bool):
        """Pass ``g``'s rows of ``out_q`` / ``out_s`` to their owners (one copy
        each per owner with rows), or wait for those copies to leave. A copy
        to this rank itself is local and counted on the send semaphores; the
        arrival wait counts only the remote ones."""
        spec, refs = self.spec, self.refs
        par = lax.rem(g, 2)
        seg = refs["seg_s"]
        for r in range(spec.ranks):
            lo, cnt, dst = seg[3 * r, g], seg[3 * r + 1, g], seg[3 * r + 2, g]
            for which, (src, dst_ref) in enumerate(
                (
                    (
                        refs["out_q"].at[par, pl.ds(lo, cnt)],
                        refs["recv"].at[pl.ds(dst, cnt)],
                    ),
                    (
                        refs["out_s"].at[par, pl.ds(lo, cnt)],
                        refs["recv_s"].at[pl.ds(dst, cnt)],
                    ),
                )
            ):

                @pl.when((cnt > 0) & (self.rank != r))
                def _(src=src, dst_ref=dst_ref, which=which, r=r):
                    c = pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=dst_ref,
                        send_sem=refs["push_send"].at[par, which],
                        recv_sem=refs["push_recv"].at[which],
                        device_id=(r,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    if start:
                        c.start()
                    else:
                        c.wait_send()

                @pl.when((cnt > 0) & (self.rank == r))
                def _(src=src, dst_ref=dst_ref, which=which):
                    c = pltpu.make_async_copy(
                        src, dst_ref, refs["push_send"].at[par, which]
                    )
                    if start:
                        c.start()
                    else:
                        c.wait()

    def visits(self, layer, n_passes):
        """The passes (the ring's first copies were issued by the caller)."""
        spec, refs = self.spec, self.refs
        plan = refs["plan_s"]

        @pl.when(n_passes > 0)
        def _():
            self.stage(0, 0)

        @pl.loop(0, n_passes)
        def _(g):
            par = lax.rem(g, 2)

            @pl.when(g >= 2)
            def _():
                self._push(g - 2, start=False)

            self.wait_stage(g, par)

            @pl.when(g + 1 < n_passes)
            def _():
                self.stage(g + 1, 1 - par)

            n = plan[2, g]
            lower = 0
            for body in spec.bodies:

                @pl.when((n > lower) & (n <= body))
                def _(body=body):
                    self._visit(body, g, par, layer, n_passes)

                lower = body
            self._push(g, start=True)

        for back in (2, 1):

            @pl.when(n_passes >= back)
            def _(back=back):
                self._push(n_passes - back, start=False)

    # -- phase 4: combine ------------------------------------------------------------

    def _remote_routes(self):
        """Own routes served by another rank (the pushes this owner waits for)."""
        spec = self.spec
        ids = self.refs["own_ids"][...]
        lane = lax.broadcasted_iota(I32, ids.shape, 1)
        mine = (ids >= self.shard * spec.local_experts) & (
            ids < (self.shard + 1) * spec.local_experts
        )
        remote = (lane < spec.topk) & (ids < spec.experts) & jnp.logical_not(mine)
        return jnp.sum(jnp.where(remote, 1, 0))

    def wait_arrivals(self, n_routes):
        """Every pushed row and scale for this owner has landed (byte-counted
        waits of one row each, by binary pieces)."""
        refs = self.refs
        recv, recv_s = refs["recv"], refs["recv_s"]
        size = 1
        while size * 2 <= self.spec.recv_rows:
            size *= 2
        while size >= 1:

            @pl.when((n_routes & size) != 0)
            def _(size=size):
                pltpu.make_async_copy(
                    recv.at[pl.ds(0, size)],
                    recv.at[pl.ds(0, size)],
                    refs["push_recv"].at[0],
                ).wait()
                pltpu.make_async_copy(
                    recv_s.at[pl.ds(0, size)],
                    recv_s.at[pl.ds(0, size)],
                    refs["push_recv"].at[1],
                ).wait()

            size //= 2

    def _comb_copy(self, p, slot, i):
        return pltpu.make_async_copy(
            self.refs["recv"].at[p],
            self.refs["rows_c"].at[slot, i],
            self.refs["comb_sem"].at[slot],
        )

    def _comb_issue(self, step, slot):
        spec, refs = self.spec, self.refs
        pos = refs["pos_s"]
        for i in range(COMBINE_ROWS):
            for k in range(spec.topk):
                self._comb_copy(
                    pos[k, step * COMBINE_ROWS + i], slot, k * COMBINE_ROWS + i
                ).start()

    def _sh_copy(self, shared_hbm, step, slot):
        return pltpu.make_async_copy(
            shared_hbm.at[pl.ds(step * COMBINE_ROWS, COMBINE_ROWS)],
            self.refs["sh_buf"].at[slot],
            self.refs["sh_sem"].at[slot],
        )

    def combine(self, y_hbm, shared_hbm):
        """Own rows in steps of :data:`COMBINE_ROWS`: the next step's route
        rows and shared rows are fetched while this one sums."""
        spec, refs = self.spec, self.refs
        steps = spec.own // COMBINE_ROWS
        c = pltpu.make_async_copy(refs["recv_s"], refs["recv_sv"], refs["sh_sem"].at[2])
        c.start()
        self._comb_issue(0, 0)
        if shared_hbm is not None:
            self._sh_copy(shared_hbm, 0, 0).start()
        c.wait()
        pos = refs["pos_s"]

        @pl.loop(0, steps)
        def _(step):
            slot = lax.rem(step, 2)

            @pl.when(step + 1 < steps)
            def _():
                self._comb_issue(step + 1, 1 - slot)
                if shared_hbm is not None:
                    self._sh_copy(shared_hbm, step + 1, 1 - slot).start()

            # the step's route rows: one wait for all their bytes
            pltpu.make_async_copy(
                refs["rows_c"].at[slot],
                refs["rows_c"].at[slot],
                refs["comb_sem"].at[slot],
            ).wait()
            base = step * COMBINE_ROWS
            for i in range(COMBINE_ROWS):
                t = base + i
                w_row = refs["own_w"][pl.ds(t, 1), :]
                terms = []
                for k in range(spec.topk):
                    p = pos[k, t]
                    coef = refs["recv_sv"][pl.ds(p, 1), :] * jnp.broadcast_to(
                        w_row[:, k : k + 1], (1, LANES)
                    )
                    rows = refs["rows_c"][slot, k * COMBINE_ROWS + i]
                    terms.append(rows.astype(F32) * coef)
                acc = functools.reduce(jnp.add, terms)
                refs["y_tile"][i] = acc.astype(BF16)

            @pl.when(step >= 2)
            def _():
                pltpu.make_async_copy(
                    refs["y_out"].at[slot],
                    y_hbm.at[pl.ds(0, COMBINE_ROWS)],
                    refs["y_sem"].at[slot],
                ).wait()

            routed_rows = refs["y_tile"][...].reshape(COMBINE_ROWS, spec.hidden)
            out = (routed_rows.astype(F32) * ROUTE_SCALE).astype(BF16)
            if shared_hbm is not None:
                self._sh_copy(shared_hbm, step, slot).wait()
                shared_rows = refs["sh_buf"][slot]
                out = (out.astype(F32) + shared_rows.astype(F32)).astype(BF16)
            refs["y_out"][slot] = out
            pltpu.make_async_copy(
                refs["y_out"].at[slot],
                y_hbm.at[pl.ds(base, COMBINE_ROWS)],
                refs["y_sem"].at[slot],
            ).start()

        for back in (2, 1):
            if steps >= back:
                slot = (steps - back) % 2
                pltpu.make_async_copy(
                    refs["y_out"].at[slot],
                    y_hbm.at[pl.ds(0, COMBINE_ROWS)],
                    refs["y_sem"].at[slot],
                ).wait()

    # -- the call ---------------------------------------------------------------------

    def init(self):
        """Once per kernel: zero the staging rows (padding rows of a pass read
        them), the sink row of the receive buffer and its scale."""
        refs, spec = self.refs, self.spec
        refs["stage"][...] = jnp.zeros(refs["stage"].shape, FP8)
        refs["stage_s"][...] = jnp.zeros(refs["stage_s"].shape, F32)
        refs["olist_s"][spec.routes // LANES, spec.routes % LANES] = jnp.int32(0)
        zero_q = refs["out_q"].at[0, pl.ds(0, 1)]
        zero_s = refs["out_s"].at[0, pl.ds(0, 1)]
        refs["out_q"][0, pl.ds(0, 1)] = jnp.zeros((1, spec.lane_blocks, LANES), FP8)
        refs["out_s"][0, pl.ds(0, 1)] = jnp.zeros((1, LANES), F32)
        for src, dst in (
            (zero_q, refs["recv"].at[pl.ds(spec.routes, 1)]),
            (zero_s, refs["recv_s"].at[pl.ds(spec.routes, 1)]),
        ):
            c = pltpu.make_async_copy(src, dst, refs["meta_sem"].at[0])
            c.start()
            c.wait()

    def __call__(
        self,
        x_hbm,
        y_hbm,
        layer,
        valid,
        *,
        expert_layer=None,
    ):
        """One MoE layer: router layer ``layer``, expert layer ``expert_layer``
        (default ``layer``) of the expert families."""
        expert_layer = layer if expert_layer is None else expert_layer
        spec = self.spec
        # The barrier (every rank is past its previous call: its row and
        # receive buffers are free) signals at entry and waits before the
        # first remote write, under the router.
        sem = pltpu.get_barrier_semaphore()
        for offset in range(1, spec.ranks):
            pl.semaphore_signal(
                sem,
                1,
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        self.route_and_quantize(x_hbm, layer, valid)
        pl.semaphore_wait(sem, spec.ranks - 1)
        steps = self.gather_start()  # the rows fly while the routes sort
        self.sort_own()
        between = ()
        if self.spec.shared:  # under the all-gather's second step
            between = (lambda: self.shared_expert(x_hbm, layer),)
        self.exchange_meta()
        n_passes = self.plan()
        self.ex[self.spec.bodies[0]].start(
            0, n_passes, lambda g: self.refs["plan_s"][0, g], lambda g: expert_layer
        )
        self.gather_finish(steps, between)
        self.visits(expert_layer, n_passes)
        self.wait_arrivals(self._remote_routes())
        self.combine(y_hbm, self.refs["shared_out"] if self.spec.shared else None)


def _select_static(values, index):
    """``values[index]`` for a static tuple and a traced index."""
    out = jnp.int32(values[0])
    for i, v in enumerate(values[1:], start=1):
        out = jnp.where(index == i, jnp.int32(v), out)
    return out


# -- kernel layout (host side) -------------------------------------------------------


def pack_experts(spec: PrefillMoESpec, rank: int, w13, w1s, w2, w2s):
    """Stock arrays of one layer -> kernel rank ``rank``'s expert operands
    (``x_w13``, ``x_w1s``, ``x_w2``, ``x_w2s``): its shard's experts, u8 words
    and blocked scales (the stock GMM forms)."""
    local = spec.local_experts
    s = spec.shard(rank)
    part = slice(s * local, (s + 1) * local)
    return (
        routed.pack_fp4(np.asarray(w13)[part], "u8"),
        np.asarray(w1s, np.float32)[part][:, :, None],
        routed.pack_fp4(np.asarray(w2)[part], "u8"),
        np.asarray(w2s, np.float32)[part][:, :, None],
    )


# -- standalone wrapper ------------------------------------------------------------


REPLICATED = ("router_w", "router_b", "s_w13", "s_s13", "s_w2", "s_s2")


def weight_operands(spec: PrefillMoESpec, weights: dict) -> list:
    """The call's weight operands in order: ``weights`` maps each name of
    :meth:`PrefillMoESpec.shapes` to its array, the routed-expert families
    (``x_*``) to a sequence of per-layer arrays."""
    out = []
    for name in spec.shapes(1):
        value = weights[name]
        out += list(value) if name.startswith("x_") else [value]
    return out


def tile_spans(valid, own: int, rows: int, ranks: int, tile: int):
    """Window spans ``valid`` [2 n] -> those of row tile ``tile`` [2 n ranks]
    in its call's window, where rank ``r``'s rows ``r * own + tile * rows``
    .. ``+ rows`` are rows ``r * rows`` .. ``(r + 1) * rows``."""
    first = jnp.arange(ranks, dtype=I32)[:, None]
    at = first * own + tile * rows
    lo = jnp.clip(valid[0::2][None] - at, 0, rows) + first * rows
    hi = jnp.clip(valid[1::2][None] - at, 0, rows) + first * rows
    return jnp.stack([lo, hi], axis=-1).reshape(-1)


def prefill_moe_call(
    mesh, spec: PrefillMoESpec, layers: int, expert_layers: int = 1, *, interpret=None
):
    """The prefill MoE layer, timed by iterations.

    ``f(loop, valid, x, *weights)`` on ``mesh`` (one rank per device):
    ``loop`` int32 [2] = (iterations, first layer), ``valid`` int32
    [2 n] (the live window rows, :func:`in_spans`); ``x`` BF16 [window, H]
    sharded by rank (own rows); the weights in :func:`weight_operands` order:
    the router and the shared expert replicated, stacked ``layers`` deep; each
    routed-expert family as ``expert_layers`` operands, one per layer, each
    the stock per-layer array of every rank concatenated along the expert
    axis ([ranks * 48, ...], sharded by rank: a rank reads its own stock array
    in place). Iteration
    ``i`` runs layer ``(first + i) % layers`` with expert operand ``(first +
    i) % expert_layers``. Returns (y [window, H] BF16, route ids [window, 128]
    int32, route weights FP32) of the last iteration.
    """
    from jax.sharding import PartitionSpec as P

    (axis,) = mesh.axis_names
    whole, (spec, tiles) = spec, spec.kernel_tiles()
    scratch = spec.scratch()
    work = spec.workspace()
    names = list(scratch)
    shapes = spec.shapes(layers)
    weight_names = list(shapes)
    counts = [expert_layers if n.startswith("x_") else 1 for n in weight_names]

    def kernel(count_ref, valid_ref, x_hbm, *rest):
        nw = sum(counts)
        weights, at = {}, 0
        for name, count in zip(weight_names, counts):
            group = rest[at : at + count]
            at += count
            if name.startswith("x_"):
                weights[name] = layered.PerLayer(group).only(range(count))
            else:
                weights[name] = group[0]
        y_hbm, ids_out, w_out = rest[nw : nw + 3]
        refs = dict(zip(work, rest[nw + 3 : nw + 3 + len(work)]))
        refs |= dict(zip(names, rest[nw + 3 + len(work) :]))
        rank = lax.axis_index(axis)
        moe = spec.build(weights, refs, rank)
        moe.init()

        first = count_ref[1]

        @pl.loop(0, count_ref[0])
        def _(i):
            moe(
                x_hbm,
                y_hbm,
                lax.rem(first + i, layers),
                valid_ref,
                expert_layer=lax.rem(first + i, expert_layers),
            )

        # The route tables leave through HBM: an XLA fusion consuming a VMEM
        # pallas output can fail to compile.
        sem = refs["meta_sem"]
        copies = [
            pltpu.make_async_copy(refs["own_ids"], ids_out, sem.at[0]),
            pltpu.make_async_copy(refs["own_w"], w_out, sem.at[1]),
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    smem = pltpu.MemorySpace.SMEM
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((spec.own, spec.hidden), BF16),
            jax.ShapeDtypeStruct((spec.own, LANES), I32),
            jax.ShapeDtypeStruct((spec.own, LANES), F32),
            *work.values(),
        ),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 2
        + [pl.BlockSpec(memory_space=pltpu.HBM)]
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * sum(counts),
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            *(pl.BlockSpec(memory_space=pltpu.HBM) for _ in work),
        ),
        scratch_shapes=[scratch[n] for n in scratch],
        compiler_params=prefill_build.compiler_params(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_prefill_moe",
    )

    def local(count, valid, x, *weights):
        lead = (x,)
        if tiles == 1:
            return call(count, valid, *lead, *weights)[:3]
        rows = spec.own
        outs = [
            call(
                count,
                tile_spans(valid, whole.own, rows, spec.ranks, t),
                *(a[t * rows : (t + 1) * rows] for a in lead),
                *weights,
            )[:3]
            for t in range(tiles)
        ]
        return tuple(jnp.concatenate(parts, axis=0) for parts in zip(*outs))

    sharded = [
        P() if n in REPLICATED else P(axis)
        for n, count in zip(weight_names, counts)
        for _ in range(count)
    ]
    return prefill_build.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P(), P(axis), *sharded),
            out_specs=(P(axis),) * 3,
            check_vma=False,
        )
    )
