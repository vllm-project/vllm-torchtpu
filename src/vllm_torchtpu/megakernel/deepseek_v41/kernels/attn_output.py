# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped attention output projection of one rank (o_group ``g``) and the
sublayer's all-reduce.

Rank ``g`` holds the attention output of heads ``8g .. 8g + 7`` ([rows, 8,
512] BF16), ``wo_a`` group ``g`` (stock per-channel FP8 [4096, 1024]) and
rows ``1024g .. 1024g + 1023`` of ``wo_b`` (FP8 [1024, 5120], the stock
column scales):

1. ``y = wo_a_g(x)``: each group row quantized with the stock BF16 inverse
   ``bf16(448 / amax)``, FP8 x FP8, ``(acc / inverse) * scale`` rounded to
   BF16, as the stock ``wo_a_projection`` / fused output projection;
2. ``partial = (q(y) @ wo_b_g) * row_scale * column_scale`` in FP32, rows
   quantized ``clip(y / (amax * (1 / 448)))``. Deviation from stock: the row
   maximum is this rank's 1024 columns, not the whole 8192 (finer scales);
3. the 8-rank all-reduce of the partials (BF16 wire, FP32 sums, BF16
   result; ``collectives.AllReduce``). Deviation from stock: stock sums the
   whole K = 8192 in one MXU accumulation and rounds once.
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
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import collectives, dense

BF16, F32 = jnp.bfloat16, jnp.float32
HIDDEN = 5120
HEAD_DIM = 512
GROUP_HEADS = 8
GROUP_IN = GROUP_HEADS * HEAD_DIM  # 4096
O_LORA = 1024
VMEM_LIMIT = 60 << 20


def default_algorithm(rows: int) -> str:
    """The fastest all-reduce form by rows on one host."""
    if rows <= 2:
        return "oneshot"
    if rows <= 4:
        return "twolevel"
    if rows <= 16:
        return "rsag"
    return "hier"


# Rows per all-reduce call above which the reduction runs in row tiles (its
# inboxes grow with rows).
AR_TILE = 96
# Scratch that only lives during the projection (see ``scratch(scoped=...)``).
SCOPED = ("a_lhs", "a_row_factor", "b_lhs", "b_row_factor", "y", "partial")


@dataclasses.dataclass(frozen=True)
class OutputSpec:
    """``rows`` rows (a multiple of 16) of which the first ``live`` are
    reduced (default all), ``ranks`` o_groups (one per rank)."""

    rows: int
    live: int | None = None
    ranks: int = 8
    algorithm: str | None = None  # None: by rows
    wo_a_chunk: int = 256
    wo_a_depth: int = 4
    wo_b_chunk: int = 1280
    wo_b_depth: int = 4

    def __post_init__(self):
        if self.rows % 16:
            raise ValueError("rows must be a multiple of 16 (BF16 tiles)")
        if not 0 < self.live_rows <= self.rows:
            raise ValueError("live rows must be in [1, rows]")

    @property
    def live_rows(self) -> int:
        return self.rows if self.live is None else self.live

    @property
    def ar_rows(self) -> int:
        """Rows per all-reduce call (a tile of the live rows)."""
        live = self.live_rows
        if live <= AR_TILE:
            return live
        return next(r for r in (96, 64, 48, 32, 16, 8) if live % r == 0)

    @property
    def wo_a(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.rows,
            k=GROUP_IN,
            n=O_LORA,
            quant="group",
            chunk_columns=self.wo_a_chunk,
            depth=self.wo_a_depth,
        )

    @property
    def wo_b(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.rows,
            k=O_LORA,
            n=HIDDEN,
            quant="reciprocal",
            chunk_columns=self.wo_b_chunk,
            depth=self.wo_b_depth,
        )

    @property
    def all_reduce(self) -> collectives.AllReduceSpec:
        return collectives.AllReduceSpec.for_rows(
            self.ar_rows, HIDDEN, self.ranks, algorithm=self.algorithm
        )

    def scratch(self, scoped: bool | None = None) -> dict[str, Any]:
        """The scratch, by name; ``scoped`` True / False selects the part that
        lives only during the projection (``SCOPED``) / the rest (weight rings
        prefetched ahead, all-reduce inboxes)."""
        refs = {f"a_{k}": v for k, v in self.wo_a.scratch().items()}
        refs |= {f"b_{k}": v for k, v in self.wo_b.scratch().items()}
        refs |= {f"ar_{k}": v for k, v in self.all_reduce.scratch().items()}
        refs["y"] = pltpu.VMEM((self.rows, O_LORA), BF16)
        # The wire rounds the partial to BF16, so it is kept in BF16.
        refs["partial"] = pltpu.VMEM((self.rows, HIDDEN), BF16)
        if scoped is None:
            return refs
        return {k: v for k, v in refs.items() if (k in SCOPED) == scoped}

    def vmem_bytes(self, scoped: bool | None = None) -> int:
        """Static scratch; the caller's input and output rows come on top."""
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch(scoped).items()
            if not name.endswith("_sem")
        )


class OutputProjection:
    """The projection and all-reduce of ``spec`` over its scratch ``refs``,
    HBM weights ``wa`` / ``sa`` / ``wb`` / ``sb`` (:func:`pack_layer`) and this
    rank's index ``rank`` (its o_group)."""

    def __init__(self, spec: OutputSpec, weights: dict, refs: dict, rank):
        self.spec, self.refs = spec, refs

        def sub(prefix):
            return {
                k[len(prefix) :]: v for k, v in refs.items() if k.startswith(prefix)
            }

        self.wo_a = dense.DenseStream(
            spec.wo_a, weights["wa"], weights["sa"], sub("a_")
        )
        self.wo_b = dense.DenseStream(
            spec.wo_b, weights["wb"], weights["sb"], sub("b_")
        )
        self.reduce = collectives.AllReduce(spec.all_reduce, sub("ar_"), rank)

    def bind(self, scoped: dict) -> None:
        """Use ``scoped`` (refs of ``scratch(scoped=True)``) for this call."""
        self.refs.update(scoped)
        for prefix, stream in (("a_", self.wo_a), ("b_", self.wo_b)):
            stream.refs.update(
                {k[len(prefix) :]: v for k, v in scoped.items() if k.startswith(prefix)}
            )

    def positions(self, call):
        return tuple(
            lax.rem(call * s.chunks, s.slots) for s in (self.spec.wo_a, self.spec.wo_b)
        )

    def start(self, layer, bases=(0, 0)) -> None:
        self.wo_a.start(layer, bases[0])
        self.wo_b.start(layer, bases[1])

    def wait_started(self, layer, bases=(0, 0)) -> None:
        self.wo_a.wait_started(layer, bases[0])
        self.wo_b.wait_started(layer, bases[1])

    def __call__(
        self,
        attn,
        layer,
        out,
        slot,
        *,
        bases=(0, 0),
        next_layer=None,
        next_bases=None,
        before_reduce=None,
    ) -> None:
        """``out`` [live, 5120] (any float dtype) = the summed projection of
        every rank's ``attn`` [rows, 8, 512] BF16 (a ref, or ``attn(start,
        size)`` returning those rows); ``slot`` alternates between all-reduce
        calls. Expects :meth:`start` for ``(layer,
        bases)``; ``before_reduce()`` runs between wo_b and the all-reduce
        (a prefetch point)."""
        spec, refs = self.spec, self.refs
        nb = (None, None) if next_bases is None else next_bases

        def x(start, size):
            if callable(attn):
                return attn(start, size).reshape(size, GROUP_IN)
            return attn[pl.ds(start, size)].reshape(size, GROUP_IN)

        self.wo_a(
            x, layer, refs["y"], base=bases[0], next_layer=next_layer, next_base=nb[0]
        )
        self.wo_b(
            refs["y"],
            layer,
            refs["partial"],
            base=bases[1],
            next_layer=next_layer,
            next_base=nb[1],
        )
        if before_reduce is not None:
            before_reduce()
        tile = spec.ar_rows
        tiles = spec.live_rows // tile
        for j in range(tiles):
            # Inbox parity alternates over every all-reduce call, given that
            # ``slot`` alternates between projection calls.
            parity = lax.rem(slot * tiles + j, 2) if tiles > 1 else slot
            rows = pl.ds(j * tile, tile)
            self.reduce.reduce(refs["partial"][rows], out.at[rows], parity)


# -- the owner rank's whole projection (attention mode "own") -----------------

GROUPS = 8
# Scratch that only lives during the owner's projection.
OWNER_SCOPED = ("a_lhs", "a_row_factor", "b_lhs", "b_row_factor", "y", "result")


@dataclasses.dataclass(frozen=True)
class OwnerOutputSpec:
    """The stock TP1 output projection of ``rows`` rows (the owner rank's
    requests; the first ``live`` are written): every group's ``wo_a`` (the
    stock per-group numerics, as :class:`OutputProjection`), then the whole
    ``wo_b`` over K = 8192 in one accumulation with the row maximum of the
    whole ``y`` row, as stock does. No all-reduce."""

    rows: int
    live: int | None = None
    wo_a_chunk: int = 512  # two chunks per group: the next group's prefetch
    wo_a_depth: int = 2
    wo_b_chunk: int = 256
    wo_b_depth: int = 4

    def __post_init__(self):
        if self.rows % 16:
            raise ValueError("rows must be a multiple of 16 (BF16 tiles)")
        if not 0 < self.live_rows <= self.rows:
            raise ValueError("live rows must be in [1, rows]")

    @property
    def live_rows(self) -> int:
        return self.rows if self.live is None else self.live

    @property
    def wo_a(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.rows,
            k=GROUP_IN,
            n=O_LORA,
            quant="group",
            chunk_columns=self.wo_a_chunk,
            depth=self.wo_a_depth,
        )

    @property
    def wo_b(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.rows,
            k=GROUPS * O_LORA,
            n=HIDDEN,
            quant="reciprocal",
            chunk_columns=self.wo_b_chunk,
            depth=self.wo_b_depth,
        )

    def scratch(self, scoped: bool | None = None) -> dict[str, Any]:
        refs = {f"a_{k}": v for k, v in self.wo_a.scratch().items()}
        refs |= {f"b_{k}": v for k, v in self.wo_b.scratch().items()}
        refs["y"] = pltpu.VMEM((self.rows, GROUPS * O_LORA), BF16)
        refs["result"] = pltpu.VMEM((self.rows, HIDDEN), BF16)  # stock BF16 out
        if scoped is None:
            return refs
        return {k: v for k, v in refs.items() if (k in OWNER_SCOPED) == scoped}

    def vmem_bytes(self, scoped: bool | None = None) -> int:
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch(scoped).items()
            if not name.endswith("_sem")
        )


class OwnerProjection:
    """The owner's projection over its scratch ``refs`` and HBM weights
    (:func:`pack_owner_layer`): ``wa`` [layers * 8, 4096, 1024] (group ``g``
    of layer ``l`` at ``8 l + g``), ``wb`` [layers, 8192, 5120]."""

    def __init__(self, spec: OwnerOutputSpec, weights: dict, refs: dict):
        self.spec, self.refs = spec, refs

        def sub(prefix):
            return {
                k[len(prefix) :]: v for k, v in refs.items() if k.startswith(prefix)
            }

        self.wo_a = dense.DenseStream(
            spec.wo_a, weights["wa"], weights["sa"], sub("a_")
        )
        self.wo_b = dense.DenseStream(
            spec.wo_b, weights["wb"], weights["sb"], sub("b_")
        )

    def bind(self, scoped: dict) -> None:
        self.refs.update(scoped)
        for prefix, stream in (("a_", self.wo_a), ("b_", self.wo_b)):
            stream.refs.update(
                {k[len(prefix) :]: v for k, v in scoped.items() if k.startswith(prefix)}
            )

    def _a_base(self, call, group):
        s = self.spec.wo_a
        return lax.rem((call * GROUPS + group) * s.chunks, s.slots)

    def positions(self, call):
        s = self.spec.wo_b
        return self._a_base(call, 0), lax.rem(call * s.chunks, s.slots)

    def start(self, layer, bases=(0, 0)) -> None:
        self.wo_a.start(layer * GROUPS, bases[0])
        self.wo_b.start(layer, bases[1])

    def wait_started(self, layer, bases=(0, 0)) -> None:
        self.wo_a.wait_started(layer * GROUPS, bases[0])
        self.wo_b.wait_started(layer, bases[1])

    def __call__(self, attn, layer, out, *, call, before_wo_b=None) -> None:
        """``out`` [live, 5120] = the projection of ``attn`` [rows, 64, 512]
        BF16 (ref; group ``g`` = heads 8g .. 8g + 7); ``call`` counts this
        chain's projections (ring positions). Expects :meth:`start`.
        ``before_wo_b()`` runs between the two products (a prefetch point)."""
        spec, refs = self.spec, self.refs
        y = refs["y"]
        for g in range(GROUPS):

            def x(start, size, g=g):
                rows = attn[pl.ds(start, size), pl.ds(g * GROUP_HEADS, GROUP_HEADS), :]
                return rows.reshape(size, GROUP_IN)

            last = g == GROUPS - 1
            self.wo_a(
                x,
                layer * GROUPS + g,
                y.at[:, pl.ds(g * O_LORA, O_LORA)],
                base=self._a_base(call, g),
                next_layer=None if last else layer * GROUPS + g + 1,
                next_base=None if last else self._a_base(call, g + 1),
            )
        if before_wo_b is not None:
            before_wo_b()
        self.wo_b(y, layer, refs["result"], base=self.positions(call)[1])
        out[...] = refs["result"][pl.ds(0, spec.live_rows), :].astype(out.dtype)


def pack_owner_layer(spec: OwnerOutputSpec, wo_a, wo_a_scale, wo_b, wo_b_scale):
    """One layer of the owner's (replicated, full) HBM weights from the
    stock-converted ``wo_a`` FP8 [4096, 8192] + FP32 [8192] and ``wo_b`` FP8
    [8192, 5120] + FP32 [5120]: ``wa`` [8, 4096, 1024] (stack the layers to
    [layers * 8, ...]), ``wb`` [8192, 5120]."""
    groups = [slice(g * O_LORA, (g + 1) * O_LORA) for g in range(GROUPS)]
    return {
        "wa": np.stack([dense.pack_weight(spec.wo_a, wo_a[:, c]) for c in groups]),
        "sa": np.stack([dense.pack_scales(spec.wo_a, wo_a_scale[c]) for c in groups]),
        "wb": dense.pack_weight(spec.wo_b, wo_b),
        "sb": dense.pack_scales(spec.wo_b, wo_b_scale),
    }


# -- kernel layout (host side) ------------------------------------------------


def pack_layer(spec: OutputSpec, wo_a, wo_a_scale, wo_b, wo_b_scale, rank: int):
    """One layer of rank ``rank``'s HBM weights from the stock-converted
    ``wo_a`` FP8 [4096, 8192] + FP32 [8192] (group ``g`` = columns 1024g..)
    and ``wo_b`` FP8 [8192, 5120] + FP32 [5120] (rows of group ``g``)."""
    cols = slice(rank * O_LORA, (rank + 1) * O_LORA)
    return {
        "wa": dense.pack_weight(spec.wo_a, wo_a[:, cols]),
        "sa": dense.pack_scales(spec.wo_a, wo_a_scale[cols]),
        "wb": dense.pack_weight(spec.wo_b, wo_b[cols, :]),
        "sb": dense.pack_scales(spec.wo_b, wo_b_scale),
    }


# -- standalone wrapper -------------------------------------------------------


def output_call(mesh, spec: OutputSpec, layers: int, *, interpret=None):
    """``f(iterations, attn, wa, sa, wb, sb)`` over the mesh's ranks:
    ``attn`` [ranks * rows, 8, 512] and the per-rank weights (leading rank
    axis, then layers) sharded; iteration ``i`` runs layer ``i % layers``.
    Returns every rank's last result [ranks * live, 5120] (BF16 values in
    FP32)."""
    (axis,) = mesh.axis_names
    scratch = spec.scratch()
    names = list(scratch)

    def kernel(count_ref, attn, wa, sa, wb, sb, out, *scratch_refs):
        refs = dict(zip(names, scratch_refs))
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        weights = {"wa": wa, "sa": sa, "wb": wb, "sb": sb}
        proj = OutputProjection(spec, weights, refs, rank)
        count = count_ref[0]
        proj.start(0)

        @pl.loop(0, count)
        def _(i):
            proj(
                attn,
                lax.rem(i, layers),
                out,
                lax.rem(i, 2),
                bases=proj.positions(i),
                next_layer=lax.rem(i + 1, layers),
                next_bases=proj.positions(i + 1),
            )

        proj.wait_started(lax.rem(count, layers), proj.positions(count))

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.live_rows, HIDDEN), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=vmem),
        ]
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=[scratch[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_attn_output",
    )

    def local(count, attn, wa, sa, wb, sb):
        return call(count, attn, wa[0], sa[0], wb[0], sb[0])

    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P(axis), P(axis), P(axis), P(axis), P(axis)),
            out_specs=P(axis),
            check_vma=False,
        )
    )
