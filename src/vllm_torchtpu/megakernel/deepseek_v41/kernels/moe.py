# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE sublayer of one decode layer as one in-call building block.

Every rank holds all ``T`` rows of the MoE input (``ffn_norm`` output, BF16)
and leaves the same BF16 ``[T, hidden]`` MoE output, after one all-reduce of
its FP32 partial. Per call (:meth:`MoELayer.__call__`):

1. **Router** (replicated): ``logits = bf16(x @ W)`` widened to FP32 (the
   stock gate matmul has a BF16 output), :func:`experts.route` (top-k of
   sqrtsoftplus + bias, normalized). The routed scale (x1.5) is folded into
   the routing weights. Rows at or past ``valid_rows`` and rows without a
   finite logit route nowhere.
2. **First copies** (WS-04): the first visits' expert copies are issued from
   the vector routes, before the plan exists.
3. **Plan** (MO-01): the routes go to SMEM and a scalar walk lists one visit
   per distinct expert this rank serves, in first-pick order (row 0's picks
   first, which is what the early copies assumed); the ring's remaining
   first copies follow (WS-05). Gathered expert-TP visits (more rows than a
   dense feed takes) plan from row-tile bitmasks per expert instead.
4. **Shared expert** (TP8 on the intermediate, stock per-channel FP8, weights
   prefetched by :meth:`MoELayer.prefetch`, WS-06): gate/up of this rank's
   columns, the stock SwiGLU (BF16 clamps, BF16-rounded sigmoid, BF16
   products), the down product of this rank's rows into the partial. It runs
   while the routes travel to SMEM and the first expert copies fly. The down
   input is quantized with this rank's row maximum (``shared_rowmax="local"``)
   or, as the stock does over the whole row, with the maximum over the ranks
   (``"global"``: an all-gather of the maxima that travels under the first
   routed visits; the down product then runs before visit
   :data:`SHARED_AT`).
5. **Routed experts** (:mod:`experts`): expert-TP (``tp``, a rank's column
   slice of every visited expert of its group) or EP8 (``ep``, whole experts,
   the stock per-device arrays). Visits take every row (dense feed) up to
   :data:`DENSE_MAX` rows (expert-TP :data:`TP_DENSE_MAX`); above, the
   expert's routed rows are gathered, expert-TP as whole 8-row tiles.
6. One all-reduce of the partial (``1.5 * routed + shared``), BF16 wire with
   FP32 sums.

With ``MoESpec.owned`` (attention DP with the residual on its owner: rank
``o`` owns ``T / 8`` rows) the call takes the owner's rows, all-gathers them
(:class:`collectives.OwnerAllGather`), runs steps 1-5 on every row as above
and reduce-scatters the partial back to the owners
(:class:`collectives.OwnerReduceScatter`) in the all-reduce's sum order, so
each owner's rows carry the replicated layer's bits. The shared expert stays
TP8 on the gathered rows inside that sum (on the owner alone it would need the
whole shared weights per rank and change the sum).

Rounding points against the stock path (``epic/dsv41`` fused_ep_w4a8 and the
separate shared expert): the stock rounds each expert output to BF16 then FP8
(its push), the routed sum to BF16, its x1.5 product to BF16 and the shared
output to BF16; here every expert term stays FP32 and each rank's partial is
rounded once to BF16 for the wire and the sum once to BF16. Rows the stock
quantizes whole but this layout splits over ranks (the shared down input,
expert-TP intermediates) use the rank's own row maximum (finer than stock);
``shared_rowmax="global"`` keeps the stock's for the shared down input.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import collectives, dense
from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed

from .common import dot_f32, round_up, strip_prefix

BF16, F32, FP8, I32 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn, jnp.int32
LANES = 128
SWIGLU_LIMIT = 10.0
EP_MIN_ROWS = 33  # expert-TP below this many rows, EP8 from it
DENSE_MAX = 32  # visits take every row up to this many rows (one LHS pass)
# Expert-TP visits take every row up to this many rows.
TP_DENSE_MAX = 48
# Gathered EP visits hold up to this many rows in one weight pass (fewer past
# BIG_ROWS_T rows, where the row buffers compete for VMEM).
BIG_MAX, BIG_MAX_LARGE_T, BIG_ROWS_T = 128, 64, 192
# Gathered expert-TP visits take whole 8-row tiles of the rows, up to this many
# in the small and the big visit body.
TP_TILES, TP_BIG_TILES = 4, 8
# Past AR_WHOLE_ROWS rows the all-reduce runs in pieces of at most AR_PIECE_ROWS
# rows (its inboxes grow with the rows; 2 x 144 at T288, 3 x 128 at T384).
AR_WHOLE_ROWS, AR_PIECE_ROWS = 192, 144
# ``MoESpec.debug``: "no_pipeline" runs the TP visits unpipelined, a test-only
# reference form of the pipelined visits.
DEBUG_FORMS = ("no_pipeline",)
# With global row maxima the shared down product runs before this routed visit,
# so the maxima exchange travels under the first visits.
SHARED_AT = {"tp": 3, "ep": 1}
ROWMAX = ("local", "global")
VMEM_LIMIT = 60 << 20


def default_layout(rows: int) -> str:
    return "tp" if rows < EP_MIN_ROWS else "ep"


def default_algorithm(rows: int) -> str:
    """The all-reduce form by rows: the shared selection."""
    return collectives.default_algorithm(rows)


def default_slots(layout: str) -> int:
    return 4 if layout == "tp" else 6


@dataclasses.dataclass(frozen=True)
class MoESpec:
    """One MoE site: ``rows`` rows per step (``T``) over ``ranks`` ranks."""

    rows: int
    layout: str = ""
    hidden: int = 5120
    experts: int = 384
    topk: int = 6
    intermediate: int = 2560  # routed, padded
    logical: int = 2304  # routed, real
    shared: int = 2304  # shared expert intermediate (all ranks)
    ranks: int = 8
    split: int = routed.SPLIT  # expert-TP (``ExpertSpec.split``)
    slots: int = 0
    route_scale: float = 1.5
    algorithm: str = ""
    early_issue: bool = True
    ahead_priority: int = 0
    shared_rowmax: str = "local"
    ep_fp8_wire: bool = False  # EP: the stock FP8 rounding of each expert output
    ep_words: str = "u32"  # EP weight storage (``ExpertSpec.ep_words``)
    ep_scale_layout: str = "flat"  # EP scale tables (``ExpertSpec.ep_scale_layout``)
    # The stock shard kernel rank r holds (experts, expert-TP and shared
    # intermediate slices); empty = the identity.
    shard_of_rank: tuple[int, ...] = ()
    # One whole all-reduce call whose buffers reuse the visits' (dead by then)
    # in a scope, behind a handshake with the peers (EP gathered visits).
    ar_scoped: bool = False
    # Owner rows: the input and output are this rank's ``rows // ranks`` rows
    # (owner ``o``'s at ``o * owned_p`` of the gathered, padded layout); an
    # all-gather before and a reduce-scatter after, on scoped buffers.
    owned: bool = False
    # Gathered EP visits: the router and the shared expert (dead once the
    # visits start) share their VMEM with the visits' row buffers, two scopes
    # per call inside which the call issues its own :meth:`MoELayer.prefetch`.
    phase_scoped: bool = False
    debug: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.layout:
            object.__setattr__(self, "layout", default_layout(self.rows))
        if not self.algorithm:
            object.__setattr__(self, "algorithm", default_algorithm(self.rows))
        if not self.slots:
            object.__setattr__(self, "slots", default_slots(self.layout))
        if self.shared_rowmax not in ROWMAX:
            raise ValueError(f"shared_rowmax must be one of {ROWMAX}")
        if set(self.debug) - set(DEBUG_FORMS):
            raise ValueError(f"debug forms are {DEBUG_FORMS}")
        if self.shared % self.ranks:
            raise ValueError("the shared intermediate must split over the ranks")
        if 2 * (self.shared_width % LANES) > LANES:
            raise ValueError(
                "a rank's shared gate and up remainders must share one lane tile"
            )
        if (self.ar_scoped or self.owned) and self.dense_feed:
            raise ValueError("scoped all-reduce buffers reuse gathered visit buffers")
        if self.phase_scoped and (self.dense_feed or self.ar_scoped or self.owned):
            raise ValueError("phase scopes are for gathered visits")
        if self.tile_gather and self.rows_p > 32 * 8:
            raise ValueError("gathered expert-TP visits mask at most 32 row tiles")
        if self.phase_scoped and self.shared_rowmax != "local":
            raise ValueError("the shared expert ends before the phase-scoped visits")
        if self.owned and self.rows % self.ranks:
            raise ValueError("owner rows split the rows evenly over the ranks")
        if self.shard_of_rank and sorted(self.shard_of_rank) != list(range(self.ranks)):
            raise ValueError("shard_of_rank must permute the ranks")
        if self.topk > 7:
            raise ValueError("the route tables hold at most 7 picks per row")
        if self.shared_rowmax == "global" and self.rows_p > LANES:
            raise ValueError("global shared row maxima need rows <= 128")
        self.expert_spec  # noqa: B018

    # -- geometry -------------------------------------------------------------

    def shard(self, rank: int) -> int:
        """The stock shard kernel rank ``rank`` holds."""
        return self.shard_of_rank[rank] if self.shard_of_rank else rank

    @property
    def rows_p(self) -> int:
        if self.owned:
            return self.ranks * self.owner_rows_spec.owned_p
        return round_up(self.rows, 8)

    @property
    def walk_rows(self) -> int:
        """Rows the plan walks: every row that can route (``owned``: the
        owners' blocks, padding included)."""
        return self.rows_p if self.owned else self.rows

    @property
    def owner_rows_spec(self) -> collectives.OwnerRowsSpec:
        """The owner-row collectives (``owned``): the all-reduce's tree."""
        return collectives.OwnerRowsSpec(
            owned=self.rows // self.ranks,
            hidden=self.hidden,
            ranks=self.ranks,
            tree="mesh2d" if self.algorithm == "mesh2d" else "hier",
        )

    @property
    def dense_feed(self) -> bool:
        return self.rows_p <= (TP_DENSE_MAX if self.layout == "tp" else DENSE_MAX)

    @property
    def visit_rows(self) -> int:
        """Rows of one visit: every row (dense feed), or the most rows of one
        expert a gathered visit takes in one weight pass."""
        if self.dense_feed:
            return self.rows_p
        if self.layout == "tp":
            return 8 * TP_BIG_TILES
        # (owned: by the real rows, as the replicated layer of the same T)
        big = self.rows if self.owned else self.rows_p
        cap = BIG_MAX if big <= BIG_ROWS_T else BIG_MAX_LARGE_T
        return min(round_up(self.rows_p, DENSE_MAX), cap)

    @property
    def route_lanes(self) -> int:
        """Lanes of the transposed route tables (one lane per row)."""
        return round_up(self.rows_p, LANES)

    @property
    def tile_gather(self) -> bool:
        """Gathered expert-TP visits (by 8-row tiles)."""
        return self.layout == "tp" and not self.dense_feed

    @property
    def expert_lanes(self) -> int:
        """Lanes of the per-expert plan tables."""
        return round_up(self.local_experts, LANES)

    @property
    def picks(self) -> int:
        return self.rows_p * self.topk

    @property
    def ar_pieces(self) -> int:
        if self.rows <= AR_WHOLE_ROWS or self.ar_scoped:
            return 1
        # The fewest pieces of whole sublane tiles that split the rows evenly.
        pieces = -(-self.rows // AR_PIECE_ROWS)
        while self.rows % pieces or (self.rows // pieces) % 8:
            pieces += 1
        return pieces

    @property
    def expert_spec(self) -> routed.ExpertSpec:
        return routed.ExpertSpec(
            layout=self.layout,
            rows=self.visit_rows,
            hidden=self.hidden,
            intermediate=self.intermediate,
            logical=self.logical,
            experts=self.experts,
            ranks=self.ranks,
            split=self.split,
            slots=self.slots,
            fp8_wire=self.ep_fp8_wire,
            ep_words=self.ep_words,
            ep_scale_layout=self.ep_scale_layout,
            ahead_priority=self.ahead_priority,
        )

    @property
    def local_experts(self) -> int:
        return self.expert_spec.local_experts

    @property
    def max_visits(self) -> int:
        """Visits one call can make: distinct experts, plus the extra passes
        of experts with more rows than a visit holds."""
        if self.layout == "tp":
            tiles = self.rows_p // 8
            extra = 0
            if self.tile_gather and tiles > TP_BIG_TILES:
                extra = self.picks // TP_BIG_TILES
            return min(self.picks, self.local_experts) + extra
        extra = 0 if self.dense_feed else self.picks // self.visit_rows
        return min(self.picks, self.local_experts) + extra

    @property
    def shared_width(self) -> int:
        """Shared intermediate columns of one rank."""
        return self.shared // self.ranks

    @property
    def shared_tiles(self) -> int:
        """Lane tiles of a rank's gate/up blob: a gate and an up tile per
        whole 128 columns, and one tile for the two remainders."""
        full, tail = divmod(self.shared_width, LANES)
        return 2 * full + (1 if tail else 0)

    @property
    def shared_up_width(self) -> int:
        """Lanes of a rank's gate/up blob: whole 256-lane MXU tiles (Mosaic's
        FP8 dots at a few rows round an odd 128-lane tile differently from the
        stock's 256-wide windows)."""
        return round_up(self.shared_tiles * LANES, 2 * LANES)

    @property
    def shared_up_spec(self) -> dense.DenseSpec:
        n = self.shared_up_width
        return dense.DenseSpec(
            rows=self.rows_p,
            k=self.hidden,
            n=n,
            quant="reciprocal",
            chunk_columns=n,
            depth=1,
        )

    @property
    def shared_down_spec(self) -> dense.DenseSpec:
        """Whole-weight ring, or 2 deep under ``phase_scoped`` (its front
        phase holds the ring beside the routed experts' slots)."""
        chunk = self.hidden // 4 if self.hidden % (4 * LANES) == 0 else self.hidden
        chunks = self.hidden // chunk
        return dense.DenseSpec(
            rows=self.rows_p,
            k=self.shared_width,
            n=self.hidden,
            quant="reciprocal",
            chunk_columns=chunk,
            depth=min(2, chunks) if self.phase_scoped else chunks,
        )

    @property
    def shared_at(self) -> int:
        return SHARED_AT[self.layout]

    @property
    def amax_spec(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(rows=8, lanes=LANES, ranks=self.ranks)

    @property
    def all_reduce_spec(self) -> collectives.AllReduceSpec:
        return collectives.AllReduceSpec.for_rows(
            self.rows // self.ar_pieces,
            self.hidden,
            self.ranks,
            algorithm=self.algorithm,
            slots=1 if self.ar_scoped else 2,
            handshake=self.ar_scoped,
        )

    def visit_scope(self) -> dict[str, Any]:
        """With ``ar_scoped``: the buffers that live from the first expert
        copies to the end of the visits (allocated per call; the all-reduce's
        buffers reuse them)."""
        if not (self.ar_scoped or self.owned):
            return {}
        full = self._scratch()
        return {
            name: full[name]
            for name in ("xq", "xs", "stage", "stage_scale")
            + tuple(
                f"x_{n}" for n in ("ring", "w1s", "w2s", "lhs", "mid", "acc1", "acc2")
            )
            if name in full
        }

    @property
    def phase_names(self) -> dict[str, tuple[str, ...]]:
        """With ``phase_scoped``: the VMEM buffers of each phase scope."""
        if not self.phase_scoped:
            return {}
        front = ("router", "router_bias", "logits", "shared_h", "shared_mid")
        visits = ("xq", "xs")
        if not self.tile_gather:
            visits += ("stage", "stage_scale")
        visits += tuple(f"x_{n}" for n in ("lhs", "mid", "acc1", "acc2"))
        vmem = {
            k
            for k, v in self._scratch().items()
            if getattr(v, "memory_space", None) == pltpu.MemorySpace.VMEM
        }
        front += tuple(sorted(k for k in vmem if k.startswith(("sup_", "sdn_"))))
        return {"front": front, "visits": visits}

    def phase_scopes(self) -> dict[str, dict[str, Any]]:
        full = self._scratch()
        return {
            phase: {name: full[name] for name in names}
            for phase, names in self.phase_names.items()
        }

    # -- HBM arrays and scratch ------------------------------------------------

    def shapes(self, layers: int, expert_layers: int | None = None):
        """HBM arrays of one rank: name -> (shape, dtype). The router is the
        same on every rank."""
        up, down = self.shared_up_spec, self.shared_down_spec
        out = {
            "router_w": ((layers, self.hidden, self.experts), BF16),
            "router_b": ((layers, 1, self.experts), F32),
            "shared_w13": (up.weight_shape(layers), FP8),
            "shared_s13": (up.scale_shape(layers), F32),
            "shared_w2": (down.weight_shape(layers), FP8),
            "shared_s2": (down.scale_shape(layers), F32),
        }
        expert_shapes = self.expert_spec.shapes(
            layers if expert_layers is None else expert_layers
        )
        out.update({f"x_{name}": value for name, value in expert_shapes.items()})
        return out

    def scratch(self) -> dict[str, Any]:
        """The call's static scratch, by name (with ``ar_scoped`` without the
        visit scope and the all-reduce buffers, which each call allocates)."""
        full = self._scratch()
        if self.phase_scoped:
            scoped = {n for names in self.phase_names.values() for n in names}
            return {k: v for k, v in full.items() if k not in scoped}
        if self.owned:
            scoped = set(self.visit_scope())
            out = {
                k: v
                for k, v in full.items()
                if k not in scoped and not k.startswith("ar_")
            }
            sync = self.owner_rows_spec.sync()
            return out | {"own_" + k: v for k, v in sync.items()}
        if not self.ar_scoped:
            return full
        scoped = set(self.visit_scope())
        buffers = {"ar_" + name for name in self.all_reduce_spec.buffers()}
        return {k: v for k, v in full.items() if k not in scoped and k not in buffers}

    def gathered_scope(self) -> dict[str, Any]:
        """``owned``: the gathered input rows, live for the whole call."""
        return {"x_rows": pltpu.VMEM((self.rows_p, self.hidden), BF16)}

    def _scratch(self) -> dict[str, Any]:
        rp, h, v = self.rows_p, self.hidden, self.max_visits
        smem = pltpu.SMEM
        refs: dict[str, Any] = {
            "router": pltpu.VMEM((h, self.experts), BF16),
            "router_bias": pltpu.VMEM((1, self.experts), F32),
            "router_sem": pltpu.SemaphoreType.DMA((2,)),
            "logits": pltpu.VMEM((rp, self.experts), BF16),
            "route_ids": pltpu.VMEM((rp, LANES), I32),
            "route_w": pltpu.VMEM((rp, LANES), F32),
            "plan_ids": pltpu.VMEM((8, self.route_lanes), I32),
            "ids_smem": smem((8, self.route_lanes), I32),
            "plan_sem": pltpu.SemaphoreType.DMA((3,)),
            "plan_expert": smem((v,), I32),
            "seen": smem((self.local_experts,), I32),
            "state": smem((8,), I32),
            "shared_h": pltpu.VMEM((rp, self.shared_up_width), BF16),
            "shared_mid": pltpu.VMEM((rp, round_up(self.shared_width, LANES)), BF16),
            "partial": pltpu.VMEM((rp, h), F32),
        }
        if self.layout == "ep" or self.tile_gather:
            refs |= {
                "counts": pltpu.VMEM((8, self.expert_lanes), I32),
                "counts_smem": smem((8, self.expert_lanes), I32),
            }
        if self.tile_gather:
            del refs["plan_ids"], refs["ids_smem"], refs["seen"]
            refs |= {
                "plan_tiles": smem((v,), I32),
                "xq": pltpu.VMEM((rp, h), F32),
                "xs": pltpu.VMEM((rp, LANES), F32),
            }
        elif not self.dense_feed:
            r = self.visit_rows
            refs |= {
                "plan_w": pltpu.VMEM((8, self.route_lanes), F32),
                "w_smem": smem((8, self.route_lanes), F32),
                "plan_start": smem((v,), I32),
                "plan_count": smem((v,), I32),
                "expert_off": smem((self.local_experts,), I32),
                "expert_fill": smem((self.local_experts,), I32),
                "plan_rows": smem((self.picks,), I32),
                "plan_weight": smem((self.picks,), F32),
                "xq": pltpu.VMEM((rp, h), F32),
                "xs": pltpu.VMEM((rp, LANES), F32),
                "stage": pltpu.VMEM((r, h), F32),
                "stage_scale": pltpu.VMEM((r, LANES), F32),
            }
        for prefix, spec in (
            ("sup_", self.shared_up_spec),
            ("sdn_", self.shared_down_spec),
            ("x_", self.expert_spec),
            ("ar_", self.all_reduce_spec),
        ) + ((("ag_", self.amax_spec),) if self.shared_rowmax == "global" else ()):
            refs |= {prefix + name: ref for name, ref in spec.scratch().items()}
        return refs

    def vmem_bytes(self) -> int:
        """Static scratch plus, with ``ar_scoped``, the larger of the visit
        scope and the all-reduce buffers."""

        def size(refs):
            total = 0
            for ref in refs.values():
                if getattr(ref, "memory_space", None) == pltpu.MemorySpace.VMEM:
                    total += math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            return total

        scoped = 0
        if self.owned:
            own = self.owner_rows_spec
            scoped = size(self.gathered_scope()) + max(
                size(self.visit_scope()), own.rs_bytes(), own.ag_bytes()
            )
        elif self.phase_scoped:
            scoped = max(size(refs) for refs in self.phase_scopes().values())
        elif self.ar_scoped:
            scoped = max(size(self.visit_scope()), size(self.all_reduce_spec.buffers()))
        return size(self.scratch()) + scoped

    def weight_bytes(self) -> dict[str, int]:
        """HBM bytes one call reads per family (routed: per visit)."""
        up, down = self.shared_up_spec, self.shared_down_spec
        return {
            "router": self.hidden * self.experts * 2 + 4 * self.experts,
            "shared": up.bytes_per_layer() + down.bytes_per_layer(),
            "routed_visit": self.expert_spec.bytes_per_visit(),
        }


def shared_swiglu(gate, up):
    """The stock ``SiluAndMulWithClamp`` on BF16 halves, in torch's lowered op
    order (the form of the stock fused shared expert)."""
    gate = jnp.minimum(gate, jnp.asarray(SWIGLU_LIMIT, gate.dtype))
    up = jnp.clip(
        up, jnp.asarray(-SWIGLU_LIMIT, up.dtype), jnp.asarray(SWIGLU_LIMIT, up.dtype)
    )
    sig = 1.0 / (jnp.exp(-gate.astype(F32)) + 1.0)
    return (gate * sig.astype(gate.dtype)) * up


def _lane_row(column, lanes: int = LANES):
    """[rows, 1] -> [1, lanes] with lane ``t`` holding row ``t`` (zero past)."""
    rows = column.shape[0]
    hit = lax.broadcasted_iota(I32, (rows, lanes), 0) == lax.broadcasted_iota(
        I32, (rows, lanes), 1
    )
    return jnp.sum(
        jnp.where(hit, jnp.broadcast_to(column, (rows, lanes)), 0.0),
        axis=0,
        keepdims=True,
    )


def _row_column(row, rows: int):
    """[1, lanes] -> [rows, 1] with row ``t`` holding lane ``t``."""
    lanes = row.shape[1]
    hit = lax.broadcasted_iota(I32, (rows, lanes), 0) == lax.broadcasted_iota(
        I32, (rows, lanes), 1
    )
    return jnp.sum(
        jnp.where(hit, jnp.broadcast_to(row, (rows, lanes)), 0.0), axis=1, keepdims=True
    )


class MoELayer:
    """The MoE sublayer of ``spec`` over HBM ``weights`` (names of
    :meth:`MoESpec.shapes`) and scratch ``refs`` (:meth:`MoESpec.scratch`);
    ``rank`` is this rank's index on the mesh axis. The kernel calls
    :func:`collectives.barrier` and :meth:`init` once before the first call.

    VMEM: the static scratch (:meth:`MoESpec.vmem_bytes`) plus the caller's
    input ``[rows_p, hidden]`` BF16 and output ``[rows, hidden]``.
    """

    def __init__(self, spec: MoESpec, weights: dict, refs: dict, rank):
        self.spec, self.weights, self.refs, self.rank = spec, weights, refs, rank
        self.shard = rank
        if spec.shard_of_rank:
            self.shard = jnp.int32(0)
            for r, shard in enumerate(spec.shard_of_rank):
                self.shard = jnp.where(rank == r, shard, self.shard)
        group = self.shard if spec.layout == "ep" else self.shard // spec.split
        self.first_expert = group * spec.local_experts
        if not spec.phase_scoped:
            self._bind_shared(refs)
        if not (spec.ar_scoped or spec.owned):
            if not spec.phase_scoped:
                self._bind(refs)
            self.all_reduce = collectives.AllReduce(
                spec.all_reduce_spec, strip_prefix(refs, "ar_"), rank
            )
        if spec.shared_rowmax == "global":
            self.amax = collectives.AllGather(
                spec.amax_spec, strip_prefix(refs, "ag_"), rank
            )

    def _bind_shared(self, refs: dict) -> None:
        """The shared expert's streams over ``refs``."""
        spec, weights = self.spec, self.weights
        self.up = dense.DenseStream(
            spec.shared_up_spec,
            weights["shared_w13"],
            weights["shared_s13"],
            strip_prefix(refs, "sup_"),
        )
        self.down = dense.DenseStream(
            spec.shared_down_spec,
            weights["shared_w2"],
            weights["shared_s2"],
            strip_prefix(refs, "sdn_"),
        )

    def _bind(self, refs: dict, small: bool = True) -> None:
        """The routed experts over ``refs`` (the visit buffers)."""
        spec, weights = self.spec, self.weights
        expert_refs = strip_prefix(refs, "x_")
        self.experts = routed.RoutedExperts(
            spec.expert_spec, strip_prefix(weights, "x_"), expert_refs, self.shard
        )
        # Gathered visits with few rows run a 32-row body over the same ring
        # and the leading rows of the per-row buffers.
        self.small = None
        if small and not spec.dense_feed and spec.visit_rows > DENSE_MAX:
            small_spec = dataclasses.replace(spec.expert_spec, rows=DENSE_MAX)
            assert DENSE_MAX == 8 * TP_TILES
            small_refs = dict(expert_refs)
            for name in ("lhs", "mid", "acc1", "acc2"):
                rows = (
                    small_spec.mid_rows
                    if name == "mid"
                    else (small_spec.lhs_rows if name == "lhs" else DENSE_MAX)
                )
                small_refs[name] = expert_refs[name].at[pl.ds(0, rows)]
            self.small = routed.RoutedExperts(
                small_spec, strip_prefix(weights, "x_"), small_refs, self.shard
            )

    # -- setup and prefetch ----------------------------------------------------

    def init(self) -> None:
        """Once per kernel: clear the plan's seen table and its stamp."""
        refs = self.refs
        if "seen" in refs:

            @pl.loop(0, self.spec.local_experts)
            def _(e):
                refs["seen"][e] = jnp.int32(-1)

        refs["state"][1] = jnp.int32(0)

    def _router_copies(self, layer):
        w, refs = self.weights, self.refs
        return (
            pltpu.make_async_copy(
                w["router_w"].at[layer], refs["router"], refs["router_sem"].at[0]
            ),
            pltpu.make_async_copy(
                w["router_b"].at[layer], refs["router_bias"], refs["router_sem"].at[1]
            ),
        )

    def prefetch(self, layer) -> None:
        """Issue the copies of ``layer``'s router and shared expert (they do
        not depend on the rows) once the previous call's buffers are dead
        (after its visits), e.g. during the next attention phase."""
        for copy in self._router_copies(layer):
            copy.start()
        self.up.start(layer)
        self.down.start(layer)

    def wait_prefetch(self, layer) -> None:
        """Retire a :meth:`prefetch` that no call consumes."""
        for copy in self._router_copies(layer):
            copy.wait()
        self.up.wait_started(layer)
        self.down.wait_started(layer)

    # -- the call --------------------------------------------------------------

    def __call__(
        self,
        x_ref,
        out_ref,
        layer,
        *,
        valid_rows,
        slot,
        expert_layer=None,
        after_visits=None,
    ) -> None:
        """``out_ref`` [rows, hidden] (any float dtype) = the BF16 MoE output
        of ``x_ref`` [rows_p, hidden] BF16 for ``layer`` (``expert_layer`` for
        the routed arrays, default the same). Expects :meth:`prefetch` of
        ``layer`` (``phase_scoped``: issued by the call). ``slot`` alternates
        between calls (collective inboxes). ``after_visits()`` runs after the
        routed visits, before the all-reduce (the caller's prefetch point).

        ``owned``: ``x_ref`` is this owner's rows [owned or owned_p, hidden]
        BF16, ``out_ref`` its [owned, hidden] output and ``valid_rows`` the
        rows of each owner that route (at most ``rows // ranks``)."""
        spec = self.spec
        expert_layer = layer if expert_layer is None else expert_layer
        if spec.owned:
            self._call_owned(
                x_ref, out_ref, layer, valid_rows, slot, expert_layer, after_visits
            )
            return
        if not spec.ar_scoped:
            self._call(x_ref, layer, valid_rows, slot, expert_layer, after_visits)
            self._reduce(out_ref, slot)
            return
        base = self.refs

        def visits(**scoped):
            self.refs = {**base, **scoped}
            self._bind(self.refs)
            self._call(x_ref, layer, valid_rows, slot, expert_layer, after_visits)
            self.refs = base

        pl.run_scoped(visits, **spec.visit_scope())
        ar_spec = spec.all_reduce_spec

        def reduce(**buffers):
            ar_refs = {**strip_prefix(base, "ar_"), **buffers}
            self.all_reduce = collectives.AllReduce(ar_spec, ar_refs, self.rank)
            self._reduce(out_ref, 0)

        pl.run_scoped(reduce, **ar_spec.buffers())

    def _call_owned(
        self, x_ref, out_ref, layer, valid_rows, slot, expert_layer, after_visits
    ):
        """All-gather of the owners' rows, the layer on every row, the
        reduce-scatter of the partial to the owners."""
        spec, base = self.spec, self.refs
        own = spec.owner_rows_spec
        sync = strip_prefix(base, "own_")

        def body(x_rows):
            def gather(**buffers):
                ag = collectives.OwnerAllGather(own, {**sync, **buffers}, self.rank)
                ag(x_ref)
                ag.unpack(x_rows)

            pl.run_scoped(gather, **own.ag_buffers())

            def visits(**scoped):
                self.refs = {**base, **scoped}
                self._bind(self.refs)
                self._call(x_rows, layer, valid_rows, slot, expert_layer, after_visits)
                self.refs = base

            pl.run_scoped(visits, **spec.visit_scope())

            def scatter(**buffers):
                rs = collectives.OwnerReduceScatter(own, {**sync, **buffers}, self.rank)
                rs(base["partial"], out_ref)

            pl.run_scoped(scatter, **own.rs_buffers())

        pl.run_scoped(body, **spec.gathered_scope())

    def _call(self, x_ref, layer, valid_rows, slot, expert_layer, after_visits):
        """Router, plan, shared expert and the routed visits into ``partial``."""
        spec, refs = self.spec, self.refs

        def expert_of(g):
            return refs["plan_expert"][g]

        def layer_of(g):
            return expert_layer

        copies = self._plan_copies()

        def front():
            """Router, first copies and shared expert; how many visits' copies
            were issued."""
            table = self._route(x_ref, layer, valid_rows)
            pre = self._early_issue(table, expert_layer) if spec.early_issue else 0
            for copy in copies:
                copy.start()
            partial = refs["partial"]
            partial[...] = jnp.zeros(partial.shape, F32)
            self._shared_up(x_ref, layer, slot)
            if spec.shared_rowmax == "local":
                self._shared_down(layer, slot)
            return pre

        def visits(pre):
            row_scale = self._routed_inputs(x_ref)
            for copy in copies:
                copy.wait()
            n = self._plan()
            # The ring's first copies that were not issued early.
            if spec.layout == "tp":
                self.experts.start(
                    pre, jnp.minimum(n, spec.slots) - pre, expert_of, layer_of
                )
            else:

                @pl.when(pre == 0)
                def _():
                    self.experts.start(0, n, expert_of, layer_of)

            self._visits(n, expert_of, layer_of, row_scale, layer, slot)

        if not spec.phase_scoped:
            visits(front())
        else:
            scopes = spec.phase_scopes()

            def scoped_front(**buffers):
                self.refs = {**refs, **buffers}
                self._bind_shared(self.refs)
                # The first copies need the ring only, which is static.
                self._bind(self.refs, small=False)
                self.prefetch(layer)
                return jnp.asarray(front(), I32)

            def scoped_visits(**buffers):
                self.refs = {**refs, **buffers}
                self._bind(self.refs)
                visits(pre)

            pre = pl.run_scoped(scoped_front, **scopes["front"])
            pl.run_scoped(scoped_visits, **scopes["visits"])
            self.refs = refs
        if after_visits is not None:
            after_visits()

    def _reduce(self, out_ref, slot) -> None:
        """The all-reduce of ``partial`` into ``out_ref`` (in row pieces)."""
        spec = self.spec
        partial = self.refs["partial"][...]
        pieces = spec.ar_pieces
        if pieces == 1:
            if spec.rows < spec.rows_p:
                partial = partial[: spec.rows]
            self.all_reduce.reduce(partial, out_ref, slot)
            return
        size = spec.rows // pieces
        for j in range(pieces):
            self.all_reduce.reduce(
                partial[j * size : (j + 1) * size],
                out_ref.at[pl.ds(j * size, size)],
                lax.rem(slot * pieces + j, 2),
            )

    # -- router and plan -------------------------------------------------------

    def _route(self, x_ref, layer, valid_rows):
        """Routes of every row into ``route_ids`` / ``route_w`` (lanes past
        ``topk``: id ``experts``, weight 0); returns the ids."""
        spec, refs = self.spec, self.refs
        for copy in self._router_copies(layer):
            copy.wait()
        # The BF16 store is the stock rounding of the gate output; a value
        # round trip could be folded away.
        refs["logits"][...] = dot_f32(x_ref[...], refs["router"][...]).astype(BF16)
        logits = refs["logits"][...].astype(F32)
        row = lax.broadcasted_iota(I32, (spec.rows_p, 1), 0)
        if spec.owned:  # each owner's block: its valid rows, then padding
            row = lax.rem(row, spec.owner_rows_spec.owned_p)
        weights, ids = routed.route(
            logits,
            refs["router_bias"][...],
            topk=spec.topk,
            scale=spec.route_scale,
            valid=row < valid_rows,
            width=LANES,
        )
        refs["route_ids"][...] = ids
        refs["route_w"][...] = weights
        # The plan's tables, one lane per row: this rank's local expert ids
        # (-1 for picks it does not serve) in rows 0 .. topk - 1 and the row's
        # count of them in row 7; the weights alike.
        offset = self.first_expert
        lane = lax.broadcasted_iota(I32, ids.shape, 1)
        local = (
            (ids >= offset) & (ids < offset + spec.local_experts) & (lane < spec.topk)
        )
        table = jnp.where(local, ids - offset, -1)
        count = jnp.sum(local.astype(I32), axis=1, keepdims=True)
        table = jnp.where(lane == 7, count, table)
        if spec.tile_gather:
            return self._tile_masks(table)
        refs["plan_ids"][...] = self._lanes_of_rows(table, -1)
        if not spec.dense_feed:
            refs["plan_w"][...] = self._lanes_of_rows(
                jnp.where(local, weights, 0.0), 0.0
            )
        if spec.layout == "ep":
            counts = jnp.zeros((1, LANES), I32)
            for k in range(spec.topk):
                pick = jnp.sum(jnp.where(lane == k, table, 0), axis=1, keepdims=True)
                counts = counts + jnp.sum(
                    jnp.where((pick == lane) & (pick >= 0), 1, 0), axis=0, keepdims=True
                )
            refs["counts"][...] = jnp.broadcast_to(counts, (8, LANES))
        return table

    def _tile_masks(self, table):
        """Gathered expert-TP: per local expert (lane) the bit mask of the 8-row
        tiles with a row that picked it and their count, into ``counts`` rows 0
        and 1; returns them as ``[1, expert_lanes]`` rows."""
        spec, refs = self.spec, self.refs
        lane = lax.broadcasted_iota(I32, table.shape, 1)
        shape = (spec.rows_p, spec.expert_lanes)
        expert = lax.broadcasted_iota(I32, shape, 1)
        hit = jnp.zeros(shape, I32)
        for k in range(spec.topk):
            pick = jnp.sum(jnp.where(lane == k, table, 0), axis=1, keepdims=True)
            hit = jnp.where(expert == pick, 1, hit)
        mask = count = jnp.zeros((1, spec.expert_lanes), I32)
        for j in range(spec.rows_p // 8):
            tile = jnp.max(hit[8 * j : 8 * j + 8], axis=0, keepdims=True)
            mask = mask + (tile << j)
            count = count + tile
        row = lax.broadcasted_iota(I32, (8, spec.expert_lanes), 0)
        refs["counts"][...] = jnp.where(row == 0, mask, jnp.where(row == 1, count, 0))
        return count

    def _lanes_of_rows(self, value, fill):
        """[rows_p, 128] -> its first 8 columns as [8, route_lanes] (lane t =
        row t), the transposed route-table layout."""
        spec = self.spec
        pad = spec.route_lanes - spec.rows_p
        if pad:
            value = jnp.concatenate(
                [value, jnp.full((pad, LANES), fill, value.dtype)], axis=0
            )
        return value.T[:8]

    def _early_issue(self, table, expert_layer):
        """WS-04: the first visits' copies from the vector routes. The TP plan
        lists row 0's picks first, so visits ``0 .. slots - 1`` are row 0's
        first picks; EP visits run in ascending local expert id, so visit 0 is
        the smallest local id picked. Returns how many visits were issued (a
        scalar)."""
        spec = self.spec
        if spec.tile_gather:  # ``table``: the tile counts by expert
            lanes = lax.broadcasted_iota(I32, table.shape, 1)
            none = spec.local_experts
            small = (table > 0) & (table <= TP_TILES)
            e, issued = jnp.int32(-1), jnp.int32(0)
            for g in range(spec.slots):
                e = jnp.min(jnp.where(small & (lanes > e), lanes, none))

                @pl.when(e < none)
                def _(e=e, g=g):
                    self.experts._issue_tp(
                        g, lambda g: e, lambda g: expert_layer, spec.ahead_priority
                    )

                issued = issued + (e < none).astype(I32)
            return issued
        rows = lax.broadcasted_iota(I32, table.shape, 0)
        lane = lax.broadcasted_iota(I32, table.shape, 1)
        if spec.layout == "tp":
            picked = (lane < spec.topk) & (table >= 0) & (rows == 0)
            first = [
                jnp.max(jnp.where(picked & (lane == j), table, -1))
                for j in range(spec.topk)
            ]
            issued = jnp.int32(0)
            for e in first:
                issue = (e >= 0) & (issued < spec.slots)

                @pl.when(issue)
                def _(e=e, g=issued):
                    self.experts._issue_tp(
                        g,
                        lambda g: e,
                        lambda g: expert_layer,
                        spec.ahead_priority,
                    )

                issued = issued + issue.astype(I32)
            return issued
        none = spec.local_experts
        e = jnp.min(jnp.where((lane < spec.topk) & (table >= 0), table, none))
        found = e < none

        @pl.when(found)
        def _():
            self.experts.start(0, 1, lambda g: e, lambda g: expert_layer)

        return found.astype(I32)

    def _plan_copies(self):
        """The copies of the route tables to SMEM (the plan reads them)."""
        spec, refs = self.spec, self.refs
        sem = refs["plan_sem"]
        if spec.tile_gather:
            return [
                pltpu.make_async_copy(refs["counts"], refs["counts_smem"], sem.at[1])
            ]
        copies = [pltpu.make_async_copy(refs["plan_ids"], refs["ids_smem"], sem.at[0])]
        if spec.layout == "ep":
            copies.append(
                pltpu.make_async_copy(refs["counts"], refs["counts_smem"], sem.at[1])
            )
        if not spec.dense_feed:
            copies.append(
                pltpu.make_async_copy(refs["plan_w"], refs["w_smem"], sem.at[2])
            )
        return copies

    def _plan(self):
        """This rank's visits; returns their count.

        TP: a scalar walk over the picks in (row, slot) order, one visit per
        distinct expert in first-pick order (rows without a pick skipped). EP:
        the local experts with picks in ascending id; with gathered rows each
        expert's rows form one slice of ``plan_rows`` (filled by a walk over
        the picks), split into visits of at most ``visit_rows`` rows."""
        spec, refs = self.spec, self.refs
        if spec.tile_gather:
            return self._tile_plan()
        state, ids = refs["state"], refs["ids_smem"]
        stamp = state[1] + 1
        state[1] = stamp
        state[0] = jnp.int32(0)
        if spec.layout == "tp":

            @pl.loop(0, spec.walk_rows)
            def _(t):
                @pl.when(ids[7, t] > 0)
                def _():
                    for k in range(spec.topk):
                        e = ids[k, t]

                        @pl.when((e >= 0) & (refs["seen"][jnp.maximum(e, 0)] != stamp))
                        def _(e=e):
                            n = state[0]
                            refs["seen"][e] = stamp
                            refs["plan_expert"][n] = e
                            state[0] = n + 1

            return state[0]
        rows = spec.visit_rows
        counts = refs["counts_smem"]
        state[2] = jnp.int32(0)  # rows listed so far

        @pl.loop(0, spec.local_experts)
        def _(e):
            c = counts[0, e]

            @pl.when(c > 0)
            def _():
                if spec.dense_feed:
                    n = state[0]
                    refs["plan_expert"][n] = e
                    state[0] = n + 1
                    return
                off = state[2]
                refs["expert_off"][e] = off
                refs["expert_fill"][e] = jnp.int32(0)
                state[2] = off + c

                @pl.loop(0, (c + rows - 1) // rows)
                def _(j):
                    n = state[0]
                    refs["plan_expert"][n] = e
                    refs["plan_start"][n] = off + j * rows
                    refs["plan_count"][n] = jnp.minimum(rows, c - j * rows)
                    state[0] = n + 1

        if not spec.dense_feed:
            weights = refs["w_smem"]

            @pl.loop(0, spec.walk_rows)
            def _(t):
                @pl.when(ids[7, t] > 0)
                def _():
                    for k in range(spec.topk):
                        e = ids[k, t]

                        @pl.when(e >= 0)
                        def _(e=e, k=k):
                            pos = refs["expert_off"][e] + refs["expert_fill"][e]
                            refs["plan_rows"][pos] = t
                            refs["plan_weight"][pos] = weights[k, t]
                            refs["expert_fill"][e] = refs["expert_fill"][e] + 1

        return state[0]

    def _tile_plan(self):
        """Gathered expert-TP: the experts of at most ``TP_TILES`` row tiles in
        ascending id, then the others in visits of at most ``TP_BIG_TILES``
        tiles, each with the mask of its tiles; ``state[2]`` is the number of
        the former."""
        spec, refs = self.spec, self.refs
        state, table = refs["state"], refs["counts_smem"]
        state[0] = jnp.int32(0)

        def add(e, mask):
            n = state[0]
            refs["plan_expert"][n] = e
            refs["plan_tiles"][n] = mask
            state[0] = n + 1

        @pl.loop(0, spec.local_experts)
        def _(e):
            c = table[1, e]

            @pl.when((c > 0) & (c <= TP_TILES))
            def _():
                add(e, table[0, e])

        state[2] = state[0]

        @pl.loop(0, spec.local_experts)
        def _(e):
            c = table[1, e]

            @pl.when(c > TP_TILES)
            def _():
                state[3] = table[0, e]

                @pl.loop(0, (c + TP_BIG_TILES - 1) // TP_BIG_TILES)
                def _(j):
                    mask = rest = state[3]
                    for _ in range(TP_BIG_TILES):
                        rest = rest & (rest - 1)
                    add(e, mask ^ rest)
                    state[3] = rest

        return state[0]

    # -- shared expert ---------------------------------------------------------

    def _shared_up(self, x_ref, layer, slot) -> None:
        """Gate/up of this rank's shared columns and the stock SwiGLU into
        ``shared_mid``; with global row maxima, the start of their exchange."""
        spec, refs = self.spec, self.refs
        self.up(x_ref, layer, refs["shared_h"])
        h = refs["shared_h"][...]
        full, tail = divmod(spec.shared_width, LANES)
        mids = []
        for t in range(full):
            gate = h[:, 2 * t * LANES : (2 * t + 1) * LANES]
            up = h[:, (2 * t + 1) * LANES : (2 * t + 2) * LANES]
            mids.append(shared_swiglu(gate, up))
        if tail:
            last = h[:, 2 * full * LANES : (2 * full + 1) * LANES]
            # The remainder tile holds `tail` gate lanes, then their up lanes.
            up = pltpu.roll(last.astype(F32), LANES - tail, 1).astype(BF16)
            value = shared_swiglu(last, up)
            lane = lax.broadcasted_iota(I32, value.shape, 1)
            mids.append(jnp.where(lane < tail, value, jnp.zeros_like(value)))
        mid = jnp.concatenate(mids, axis=1) if len(mids) > 1 else mids[0]
        refs["shared_mid"][...] = mid
        if spec.shared_rowmax == "global":
            amax = jnp.max(jnp.abs(mid.astype(F32)), axis=1, keepdims=True)
            self.amax.start(jnp.broadcast_to(_lane_row(amax), (8, LANES)), slot)

    def _shared_down(self, layer, slot) -> None:
        """The shared down product of this rank's rows into the partial; its
        input quantized with this rank's row maxima or the ranks' maximum."""
        spec, refs = self.spec, self.refs
        scale = None
        if spec.shared_rowmax == "global":
            gathered = self.amax.finish(slot)
            amax = gathered[0, 0:1, :]
            for r in range(1, spec.ranks):
                amax = jnp.maximum(amax, gathered[r, 0:1, :])
            scale = dense.row_scale(_row_column(amax, spec.rows_p), "reciprocal")
        mid = refs["shared_mid"][:, : spec.shared_width]
        self.down(mid, layer, refs["partial"], scale=scale, accumulate=True)

    # -- routed experts --------------------------------------------------------

    def _routed_inputs(self, x_ref):
        """The rows quantized per row to FP8 (the stock BF16 form): the visit
        LHS itself (dense feed; returns the row scales) or the staging the
        gathered visits read."""
        spec, refs = self.spec, self.refs
        es = spec.expert_spec
        q, s = routed.rowquant_fp8(x_ref[...])
        if spec.dense_feed:
            lhs = refs["x_lhs"]
            lhs[...] = jnp.zeros(lhs.shape, FP8)
            lhs[: spec.rows_p] = q
            return s
        refs["xq"][...] = q.astype(F32)
        refs["xs"][...] = jnp.broadcast_to(s, (spec.rows_p, LANES))
        if spec.tile_gather:
            return None
        refs["stage"][...] = jnp.zeros(refs["stage"].shape, F32)
        refs["stage_scale"][...] = jnp.zeros(refs["stage_scale"].shape, F32)
        if es.lhs_rows > es.rows:
            refs["x_lhs"][es.rows :] = jnp.zeros(
                (es.lhs_rows - es.rows, spec.hidden), FP8
            )
        return None

    def _visits(self, n, expert_of, layer_of, row_scale, layer, slot) -> None:
        spec, refs = self.spec, self.refs
        rows = spec.visit_rows
        offset = self.first_expert
        exchange = spec.shared_rowmax == "global"
        if (
            spec.layout == "tp"
            and spec.dense_feed
            and not exchange
            and "no_pipeline" not in spec.debug
        ):
            self._tp_pipelined(n, expert_of, layer_of, row_scale)
            return
        if spec.tile_gather:
            first = refs["state"][2]
            self._tp_tiles(self.small, TP_TILES, 0, first, n, expert_of, layer_of)
            self._tp_tiles(self.experts, TP_BIG_TILES, first, n, n, expert_of, layer_of)
            return

        @pl.loop(0, n)
        def _(v):
            if exchange:

                @pl.when(v == spec.shared_at)
                def _():
                    self._shared_down(layer, slot)

            if spec.dense_feed:
                e = refs["plan_expert"][v] + offset
                weight = jnp.sum(
                    jnp.where(refs["route_ids"][...] == e, refs["route_w"][...], 0.0),
                    axis=1,
                    keepdims=True,
                )
                self.experts.visit(v, expert_of, layer_of, n, row_scale, weight)
                refs["partial"][...] += refs["x_acc2"][: spec.rows_p]
                return
            count = refs["plan_count"][v]
            start = refs["plan_start"][v]
            lane = lax.broadcasted_iota(I32, (rows, 1), 0)

            # Rows past the count keep stale values; their zero weight
            # cancels them.
            def stage(i, weight):
                r = refs["plan_rows"][start + i]
                refs["stage"][pl.ds(i, 1)] = refs["xq"][pl.ds(r, 1), :]
                refs["stage_scale"][pl.ds(i, 1)] = refs["xs"][pl.ds(r, 1), :]
                return jnp.where(lane == i, refs["plan_weight"][start + i], weight)

            weight = lax.fori_loop(0, count, stage, jnp.zeros((rows, 1), F32))

            def run(experts, size):
                refs["x_lhs"][:size] = refs["stage"][:size].astype(FP8)
                scale = refs["stage_scale"][:size, 0:1]
                experts.visit(v, expert_of, layer_of, n, scale, weight[:size])

            if self.small is None:
                run(self.experts, rows)
            else:

                @pl.when(count <= DENSE_MAX)
                def _():
                    run(self.small, DENSE_MAX)

                @pl.when(count > DENSE_MAX)
                def _():
                    run(self.experts, rows)

            @pl.loop(0, count)
            def _(i):
                r = refs["plan_rows"][start + i]
                refs["partial"][pl.ds(r, 1), :] += refs["x_acc2"][pl.ds(i, 1), :]

        if exchange:

            @pl.when(n <= spec.shared_at)
            def _():
                self._shared_down(layer, slot)

    def _tp_tiles(self, experts, tiles, first, end, last, expert_of, layer_of) -> None:
        """Gathered expert-TP visits ``first .. end - 1``, pipelined as
        :meth:`_tp_pipelined`, each over the (at most ``tiles``) 8-row tiles
        that routed to its expert; a visit's unused tiles repeat a tile with
        weight 0."""
        refs = self.refs

        def tile_list(v):
            """(tile, live) of each of the visit's slots."""
            mask, out = refs["plan_tiles"][v], []
            for _ in range(tiles):
                live = mask != 0
                low = mask & -mask
                out.append((jnp.where(live, 31 - lax.clz(low), 0), live))
                mask = mask & (mask - 1)
            return out

        def rows_of(t):
            return pl.ds(8 * t, 8)

        def start(v):
            rows = [refs["xq"][rows_of(t), :] for t, _ in tile_list(v)]
            refs["x_lhs"][: 8 * tiles] = jnp.concatenate(rows, axis=0).astype(FP8)
            return experts.tp_gate_up(v, expert_of, layer_of)

        def finish(v, acc1):
            e = refs["plan_expert"][v] + self.first_expert
            table = tile_list(v)
            scales, weights = [], []
            for t, live in table:
                scales.append(refs["xs"][rows_of(t), 0:1])
                hit = (refs["route_ids"][rows_of(t), :] == e) & live
                weights.append(
                    jnp.sum(
                        jnp.where(hit, refs["route_w"][rows_of(t), :], 0.0),
                        axis=1,
                        keepdims=True,
                    )
                )
            experts.tp_down(
                v,
                acc1,
                expert_of,
                layer_of,
                last,
                jnp.concatenate(scales, axis=0),
                jnp.concatenate(weights, axis=0),
            )
            for i, (t, _) in enumerate(table):
                refs["partial"][rows_of(t), :] += refs["x_acc2"][8 * i : 8 * i + 8]

        @pl.when(first < end)
        def _():
            def body(v, acc1):
                ahead = start(v)
                finish(v - 1, acc1)
                return ahead

            finish(end - 1, lax.fori_loop(first + 1, end, body, start(first)))

    def _tp_pipelined(self, n, expert_of, layer_of, row_scale) -> None:
        """Expert-TP visits two at a time: visit v's gate/up products run in the
        same block as visit v - 1's SwiGLU, quantization and down product, so
        the MXU work of one fills the other's dependent chain."""
        spec, refs, experts = self.spec, self.refs, self.experts

        def finish(v, acc1):
            e = refs["plan_expert"][v] + self.first_expert
            weight = jnp.sum(
                jnp.where(refs["route_ids"][...] == e, refs["route_w"][...], 0.0),
                axis=1,
                keepdims=True,
            )
            experts.tp_down(v, acc1, expert_of, layer_of, n, row_scale, weight)
            refs["partial"][...] += refs["x_acc2"][: spec.rows_p]

        @pl.when(n > 0)
        def _():
            def body(v, acc1):
                ahead = experts.tp_gate_up(v, expert_of, layer_of)
                finish(v - 1, acc1)
                return ahead

            first = experts.tp_gate_up(0, expert_of, layer_of)
            finish(n - 1, lax.fori_loop(1, n, body, first))


# -- kernel layout (host side) ----------------------------------------------


def pack_router(gate_weight, bias):
    """Stock gate ``[E, H]`` BF16 and score bias ``[E]`` FP32 -> one layer of
    ``router_w`` ``[H, E]`` and ``router_b`` ``[1, E]``."""
    return (
        jnp.asarray(gate_weight, BF16).T,
        jnp.asarray(bias, F32).reshape(1, -1),
    )


def shared_columns(spec: MoESpec, rank: int) -> np.ndarray:
    """Columns of the stock shared w13 ``[H, 2 S]`` (gate, then up) in rank
    ``rank``'s blob order, -1 for zero lanes: a gate and an up tile per whole
    128 columns, one tile with the gate and up remainders, zero lanes to whole
    256-lane tiles."""
    w, s = spec.shared_width, spec.shared
    gate = np.arange(rank * w, (rank + 1) * w)
    up = s + gate
    full, tail = divmod(w, LANES)
    order = []
    for t in range(full):
        order += [gate[t * LANES : (t + 1) * LANES], up[t * LANES : (t + 1) * LANES]]
    if tail:
        order += [
            gate[full * LANES :],
            up[full * LANES :],
            np.full(LANES - 2 * tail, -1),
        ]
    order = np.concatenate(order)
    return np.concatenate([order, np.full(spec.shared_up_width - order.size, -1)])


def pack_shared(spec: MoESpec, rank: int, w13, s13, w2, s2):
    """Stock shared expert (``w13`` FP8 ``[H, 2 S]`` with its column scale
    ``[2 S]``, ``w2`` FP8 ``[S, H]`` with ``[H]``) -> rank ``rank``'s
    ``(shared_w13, shared_s13, shared_w2, shared_s2)`` of one layer."""
    up, down = spec.shared_up_spec, spec.shared_down_spec
    columns = shared_columns(spec, rank)
    keep = jnp.asarray(columns >= 0)
    safe = np.where(columns >= 0, columns, 0)
    w13 = jnp.asarray(w13)
    blob = jnp.where(keep[None, :], w13[:, safe], jnp.zeros((), w13.dtype))
    scale = jnp.where(keep, jnp.asarray(s13, F32)[safe], 0.0)
    lo = rank * spec.shared_width
    return (
        blob,
        scale.reshape(up.n_padded // LANES, LANES),
        jnp.asarray(w2)[lo : lo + spec.shared_width],
        jnp.asarray(s2, F32).reshape(down.n_padded // LANES, LANES),
    )


# -- standalone wrapper -------------------------------------------------------


def moe_call(
    mesh,
    spec: MoESpec,
    layers: int,
    expert_layers: int = 1,
    *,
    prefetch: bool = True,
    interpret=None,
):
    """The MoE sublayer, timed by iterations.

    ``f(iterations, valid_rows, x, *weights)`` on ``mesh`` (one rank per
    device): ``iterations`` and ``valid_rows`` int32 [1]; ``x`` BF16
    [rows_p, H] replicated; the weights in :meth:`MoESpec.shapes` order, the
    router replicated and the rest stacked by rank on a leading axis.
    Iteration ``i`` runs layer ``i % layers`` (routed arrays ``i %
    expert_layers``); with ``prefetch`` the next iteration's router and
    shared weights are issued after the visits, otherwise at the call's start.
    Returns (out [ranks * rows, H] BF16, route ids [ranks * rows_p, 128]
    int32, route weights FP32, visits [ranks * 8, 128] int32, partial [ranks
    * rows_p, H] FP32) of the last iteration. ``owned``: ``x`` is [rows, H]
    sharded (rank ``o``'s ``rows // ranks`` rows), ``out`` [rows, H] likewise.
    """
    from jax.sharding import PartitionSpec as P

    (axis,) = mesh.axis_names
    scratch = spec.scratch()
    names = list(scratch)
    shapes = spec.shapes(layers, expert_layers)
    weight_names = list(shapes)
    replicated = ("router_w", "router_b")
    rp = spec.rows_p
    prefetch = prefetch and not spec.phase_scoped

    def kernel(count_ref, valid_ref, x_ref, *rest):
        nw = len(weight_names)
        weights = dict(zip(weight_names, rest[:nw]))
        out_ref, ids_out, w_out, visits_out, partial_out = rest[nw : nw + 5]
        refs = dict(zip(names, rest[nw + 5 : -1]))
        out_sem = rest[-1]
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        layer_moe = MoELayer(spec, weights, refs, rank)
        layer_moe.init()
        count = count_ref[0]
        if prefetch:
            layer_moe.prefetch(0)

        @pl.loop(0, count)
        def _(i):
            layer = lax.rem(i, layers)
            if not prefetch and not spec.phase_scoped:
                layer_moe.prefetch(layer)

            def after_visits():
                if prefetch:
                    layer_moe.prefetch(lax.rem(i + 1, layers))

            layer_moe(
                x_ref,
                out_ref,
                layer,
                valid_rows=valid_ref[0],
                slot=lax.rem(i, 2),
                expert_layer=lax.rem(i, expert_layers),
                after_visits=after_visits,
            )

        if prefetch:
            layer_moe.wait_prefetch(lax.rem(count, layers))
        ids_out[...] = refs["route_ids"][...]
        w_out[...] = refs["route_w"][...]
        lane = lax.broadcasted_iota(I32, (8, LANES), 1)
        visits_out[...] = jnp.where(lane == 0, refs["state"][0], 0)
        copy = pltpu.make_async_copy(refs["partial"], partial_out, out_sem)
        copy.start()
        copy.wait()

    smem = pltpu.MemorySpace.SMEM
    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(
                (spec.rows // spec.ranks if spec.owned else spec.rows, spec.hidden),
                BF16,
            ),
            jax.ShapeDtypeStruct((rp, LANES), I32),
            jax.ShapeDtypeStruct((rp, LANES), F32),
            jax.ShapeDtypeStruct((8, LANES), I32),
            jax.ShapeDtypeStruct((rp, spec.hidden), F32),
        ),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 2
        + [pl.BlockSpec(memory_space=vmem)]
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * len(weight_names),
        out_specs=tuple(pl.BlockSpec(memory_space=vmem) for _ in range(4))
        + (pl.BlockSpec(memory_space=pltpu.HBM),),
        scratch_shapes=[scratch[name] for name in names] + [pltpu.SemaphoreType.DMA],
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_moe_{spec.layout}",
    )

    def local(count, valid, x, *weights):
        return call(
            count,
            valid,
            x,
            *(
                w if name in replicated else w[0]
                for name, w in zip(weight_names, weights)
            ),
        )

    sharded = [P() if name in replicated else P(axis) for name in weight_names]
    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P(), P(axis) if spec.owned else P(), *sharded),
            out_specs=(P(axis),) * 5,
            check_vma=False,
        )
    )
