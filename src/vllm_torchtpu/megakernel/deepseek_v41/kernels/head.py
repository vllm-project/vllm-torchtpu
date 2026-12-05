# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Embedding gather and the vocab-sharded greedy head.

Embedding (replicated BF16 table): :func:`pack_embedding` stores token ``v``
as 20 lines of 128 words, word ``k`` = column ``k`` in the low and column
``k + 2560`` in the high half, so a token is one contiguous 10 KiB DMA and
the BF16 columns come back by shifts. :class:`Embedding` also gathers the
token's layer-0 boundary row (:func:`mhc.first_boundary_table`).

Head: rank ``r`` reads vocabulary rows ``16160 r .. 16160 (r + 1)`` of the
BF16 ``lm_head`` in its stock row-major layout (the full replicated array or
the rank's slab, zero-copy), in tiles of ``tile_rows`` rows (the last one
shorter). Each tile is one BF16 x BF16 product contracting both operands'
last dimension, FP32 accumulation: bit-identical to XLA's BF16 dot. Every
tile runs the same loop body (an unrolled first product is scheduled and
rounded differently, which would break ties between identical rows). The
stock head casts both operands to FP32 and XLA's FP32 dot accumulates in
another order, so logits differ from the stock in the last bit (the products
are exact either way).

Greedy rule (the baseline's at these row counts): argmax of the FP32 logits,
ties to the lowest token id, NaN above everything (``jnp.argmax``); the stock
fused BF16-rounded head only runs at 288 rows. Per rank a running (max,
lowest id) per lane over its tiles (elementwise, strictly greater replaces),
one cross-lane pick at the end, then an all-gather of ``(value, id)`` (ids
exact in FP32) and the same pick on every rank: the maximum, then the lowest
id holding it.

Sampling (``HeadSpec.sampling``, :mod:`sampling`): a step whose rows have a
temperature runs the same loop on ``logit / T + gumbel(seed, position, id)``
for its sampled rows, so the same exchange picks a Gumbel-max sample; a
step of greedy rows runs the greedy loop above.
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
from jax.sharding import PartitionSpec as P

from . import collectives, mhc, sampling
from .common import round_up

BF16, F32, I32, U32 = jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint32
LANES = 128
HIDDEN = 5120
VOCAB = 129280
EMBED_LINES = HIDDEN // 2 // LANES  # 20
BIG = np.int32(2**30)
# The running max's start in the acceptance statistics (finite: exp(m - m') stays 0).
NEG = np.float32(-1e30)
VMEM_LIMIT = 60 << 20


# -- embedding -------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class EmbeddingSpec:
    rows: int

    @property
    def padded_rows(self) -> int:
        return round_up(self.rows, 16)

    @property
    def lanes(self) -> int:
        return round_up(self.padded_rows, LANES)

    def scratch(self) -> dict[str, Any]:
        rows = self.padded_rows
        return {
            "embed_lines": pltpu.VMEM((rows * EMBED_LINES, LANES), U32),
            "first_windows": pltpu.VMEM((rows, 2, LANES), F32),
            "embed_sem": pltpu.SemaphoreType.DMA((2,)),
        }

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(r.shape) * jnp.dtype(r.dtype).itemsize
            for n, r in self.scratch().items()
            if not n.endswith("sem")
        )


class Embedding:
    """Token rows from the packed tables. ``ids`` SMEM [padded_rows] int32."""

    def __init__(self, spec: EmbeddingSpec, refs: dict):
        self.spec, self.refs = spec, refs

    def _embed_copy(self, table, ids, t: int):
        return pltpu.make_async_copy(
            table.at[pl.ds(ids[t] * EMBED_LINES, EMBED_LINES)],
            self.refs["embed_lines"].at[pl.ds(t * EMBED_LINES, EMBED_LINES)],
            self.refs["embed_sem"].at[0],
        )

    def _first_copy(self, first_table, ids, t: int):
        return pltpu.make_async_copy(
            first_table.at[pl.ds(ids[t] // 4, 2)],
            self.refs["first_windows"].at[t],
            self.refs["embed_sem"].at[1],
        )

    def start(self, table, ids, first_table=None) -> None:
        """Issue the row DMAs of the real rows (padded rows read token 0)."""
        for t in range(self.spec.padded_rows):
            self._embed_copy(table, ids, t).start()
            if first_table is not None:
                self._first_copy(first_table, ids, t).start()

    def __call__(self, table, ids, out, first_table=None, first_rows=None) -> None:
        """``out`` [padded_rows, 5120] BF16 the embedding rows; with
        ``first_table`` also ``first_rows`` [lanes, 128] FP32 (token ``t``'s
        layer-0 row in row ``t``, lanes 0..31; zero rows beyond)."""
        spec, refs = self.spec, self.refs
        rows = spec.padded_rows
        for t in range(rows):
            self._embed_copy(table, ids, t).wait()
        lines = refs["embed_lines"]
        for g in range(rows // 16):
            for line in range(EMBED_LINES):
                words = lines[
                    pl.ds(g * 16 * EMBED_LINES + line, 16, stride=EMBED_LINES), :
                ]
                low = lax.bitcast_convert_type(words << 16, F32).astype(BF16)
                high = lax.bitcast_convert_type(words & U32(0xFFFF0000), F32).astype(
                    BF16
                )
                out[pl.ds(g * 16, 16), pl.ds(line * LANES, LANES)] = low
                out[pl.ds(g * 16, 16), pl.ds(HIDDEN // 2 + line * LANES, LANES)] = high
        if first_table is None:
            return
        assert first_rows is not None
        for t in range(rows):
            self._first_copy(first_table, ids, t).wait()
        if spec.lanes > rows:
            first_rows[pl.ds(rows, spec.lanes - rows), :] = jnp.zeros(
                (spec.lanes - rows, LANES), F32
            )
        lane = lax.broadcasted_iota(I32, (1, LANES), 1)
        for t in range(rows):
            shift = (LANES - mhc.FIRST_COLUMNS * (ids[t] % 4)) % LANES
            window = refs["first_windows"][t]
            row = pltpu.roll(window[0:1], shift, axis=1)
            first_rows[pl.ds(t, 1), :] = jnp.where(lane < mhc.FIRST_COLUMNS, row, 0.0)


def pack_embedding(embed: np.ndarray) -> np.ndarray:
    """BF16 ``[vocab, 5120]`` -> uint32 ``[vocab * 20, 128]``."""
    bits = np.asarray(embed).view(np.uint16).astype(np.uint32)
    words = bits[:, : HIDDEN // 2] | (bits[:, HIDDEN // 2 :] << 16)
    return words.reshape(-1, LANES)


def pack_first_table(table: np.ndarray) -> np.ndarray:
    """The ``[vocab / 4, 128]`` layer-0 table plus one spare line."""
    table = np.asarray(table, np.float32)
    return np.concatenate([table, np.zeros((1, LANES), np.float32)])


# -- head ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HeadSpec:
    rows: int
    ranks: int = 8
    vocab: int = VOCAB
    tile_rows: int = 512
    depth: int = 3
    logits: bool = False  # also write the FP32 logits shard to HBM
    # Temperature sampling (``sampling``): the head takes a per-row table and
    # a step mode (``Head.__call__``'s ``sample``); ``tests``: tested rows too
    # (DSpark with real acceptance).
    sampling: bool = False
    tests: bool = False

    def __post_init__(self):
        if self.tests and not self.sampling:
            raise ValueError("a testing head samples")
        if self.vocab % self.ranks:
            raise ValueError("vocab must split evenly over the ranks")

    @property
    def padded_rows(self) -> int:
        return round_up(self.rows, 16)

    @property
    def shard(self) -> int:
        return self.vocab // self.ranks

    @property
    def tiles(self) -> int:
        return -(-self.shard // self.tile_rows)

    @property
    def tail(self) -> int:
        """Rows of the last tile."""
        return self.shard - (self.tiles - 1) * self.tile_rows

    @property
    def shard_padded(self) -> int:
        return self.tiles * self.tile_rows

    @property
    def gather_spec(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(
            rows=self.padded_rows, lanes=LANES, dtype=F32, ranks=self.ranks
        )

    def scratch(self) -> dict[str, Any]:
        rows = self.padded_rows
        out = {
            "ring": pltpu.VMEM((self.depth, self.tile_rows, HIDDEN), BF16),
            "ring_sem": pltpu.SemaphoreType.DMA((self.depth,)),
            "best": pltpu.VMEM((rows, LANES), F32),
            "logit_stage": pltpu.VMEM((2, rows, self.tile_rows), F32),
            "logit_sem": pltpu.SemaphoreType.DMA((2,)),
        }
        if self.sampling:  # the per-row sampling table (sampling.row_table)
            out["smp_rows"] = pltpu.VMEM((rows, LANES), I32)
            out["smp_sem"] = pltpu.SemaphoreType.DMA((1,))
        out.update({"ag_" + k: v for k, v in self.gather_spec.scratch().items()})
        return out

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(r.shape) * jnp.dtype(r.dtype).itemsize
            for n, r in self.scratch().items()
            if not n.endswith("sem")
        )

    def bytes_per_step(self) -> int:
        return self.shard * HIDDEN * 2


def _lane_pick(value, index):
    """Per row: (max, lowest index holding it) over lanes; NaN above all."""
    nan = jnp.isnan(value)
    any_nan = jnp.max(nan.astype(I32), axis=1, keepdims=True) > 0
    top = jnp.max(jnp.where(nan, -jnp.inf, value), axis=1, keepdims=True)
    hit = (any_nan & nan) | (~any_nan & (value == top))
    pick = jnp.min(jnp.where(hit, index, BIG), axis=1, keepdims=True)
    return jnp.where(any_nan, jnp.nan, top), pick


def _better(value, best):
    """Strictly better (later candidates win only strictly): NaN beats numbers."""
    return (value > best) | (jnp.isnan(value) & ~jnp.isnan(best))


class Head:
    """The head of ``spec`` over its scratch ``refs``; ``weight`` HBM BF16
    ``[rows, 5120]`` holding vocabulary shard ``shard``'s rows from row
    ``row0`` (the full ``lm_head`` with ``row0 = shard * spec.shard``, or the
    shard's slab with ``row0 = 0``). ``rank`` is the mesh position (the
    all-gather's peers); ``shard`` (default ``rank``) turns local ids into
    vocabulary ids."""

    def __init__(self, spec: HeadSpec, refs: dict, weight, rank, row0=0, shard=None):
        self.spec, self.refs, self.weight, self.rank = spec, refs, weight, rank
        self.shard = rank if shard is None else shard
        self.row0 = row0

    def _copy(self, tile, slot, rows: int | None = None):
        rows = self.spec.tile_rows if rows is None else rows
        return pltpu.make_async_copy(
            self.weight.at[pl.ds(self.row0 + tile * self.spec.tile_rows, rows)],
            self.refs["ring"].at[slot, pl.ds(0, rows)],
            self.refs["ring_sem"].at[slot],
        )

    def _start_tile(self, tile, slot) -> None:
        """Issue ``tile`` (dynamic) into ring slot ``slot``: 128 rows, or the
        tail's rows for the last tile."""
        last = self.spec.tiles - 1

        @pl.when(tile < last)
        def _():
            self._copy(tile, slot).start()

        @pl.when(tile == last)
        def _():
            self._copy(last, slot, self.spec.tail).start()

    def _wait_tile(self, tile, slot) -> None:
        last = self.spec.tiles - 1

        @pl.when(tile < last)
        def _():
            self._copy(tile, slot).wait()

        @pl.when(tile == last)
        def _():
            self._copy(last, slot, self.spec.tail).wait()

    def _sample_columns(self):
        """The sampling table's per-row columns [rows, 1]: ``1 / T`` (FP32),
        the noise key, the excluded token and the acceptance uniform (FP32)."""
        table = self.refs["smp_rows"][...]
        inv_t = lax.bitcast_convert_type(table[:, 0:1], F32)
        key = table[:, sampling.KEY : sampling.KEY + 1]
        exclude = table[:, sampling.EXCLUDE : sampling.EXCLUDE + 1]
        u = lax.bitcast_convert_type(
            table[:, sampling.ACCEPT_U : sampling.ACCEPT_U + 1], F32
        )
        return inv_t, key, exclude, u

    def start(self) -> None:
        """Issue the first ring tiles (a prefetch the caller places early)."""
        for tile in range(min(self.spec.depth, self.spec.tiles)):
            self._start_tile(tile, tile % self.spec.depth)

    def __call__(
        self,
        hidden,
        ids_out,
        logits_out=None,
        slot=0,
        before_exchange=None,
        sample=None,
    ) -> None:
        """``ids_out`` [padded_rows, 128] int32: the token of every row in
        every lane (identical on all ranks); ``hidden`` [padded_rows, 5120]
        BF16; ``logits_out`` HBM [padded_rows, shard_padded] FP32 with
        ``spec.logits``. Expects :meth:`start`; ``before_exchange()`` runs
        between the last tile and the all-gather (a prefetch slot).

        ``sample`` (``spec.sampling``): ``(table, mode)``, the per-row table
        in HBM [padded_rows, 128] int32 (``sampling.row_table``) and the
        step's ``sample_mode`` scalar. Mode 0 runs the greedy loop; else
        sampled rows take ``logit / T`` plus their Gumbel noise, the excluded
        token removed, greedy rows their logit, through the same (max, id)
        exchange (a distributed Gumbel-max); a testing head (``spec.tests``)
        also exchanges each row's log-normalizer and excluded logit (lanes
        2-4 of the packet) for the acceptance test.

        Every tile runs the same loop body, so identical vocabulary rows get
        identical logits wherever they sit (Mosaic schedules an unrolled first
        product differently and rounds it differently)."""
        spec, refs = self.spec, self.refs
        rows, depth = spec.padded_rows, spec.depth
        best = refs["best"]
        lane = lax.broadcasted_iota(I32, (rows, LANES), 1)
        if spec.sampling != (sample is not None):
            raise ValueError("a sampling head takes its table and mode, others none")
        offset = self.shard * spec.shard  # this shard's first vocabulary id

        def logit_copy(tile, stage):
            assert logits_out is not None
            return pltpu.make_async_copy(
                refs["logit_stage"].at[stage],
                logits_out.at[:, pl.ds(tile * spec.tile_rows, spec.tile_rows)],
                refs["logit_sem"].at[stage],
            )

        def body(kind, tile, carry):
            best_value, best_index = carry[:2]
            stats = carry[2:]
            slot_t = lax.rem(tile, depth)
            self._wait_tile(tile, slot_t)
            acc = lax.dot_general(
                hidden[...],
                refs["ring"][slot_t],
                (((1,), (1,)), ((), ())),
                preferred_element_type=F32,
            )

            @pl.when(tile + depth < spec.tiles)
            def _():
                self._start_tile(tile + depth, slot_t)

            if spec.logits:
                stage = lax.rem(tile, 2)

                @pl.when(tile >= 2)
                def _():
                    logit_copy(tile - 2, stage).wait()

                refs["logit_stage"][stage] = acc
                logit_copy(tile, stage).start()
            columns = self._sample_columns() if kind != sampling.GREEDY else None
            for part in range(spec.tile_rows // LANES):
                column = lane + (tile * spec.tile_rows + part * LANES)
                value = acc[:, part * LANES : (part + 1) * LANES]
                valid = column < spec.shard
                value = jnp.where(valid, value, -jnp.inf)
                if columns is not None:
                    inv_t, key, exclude, _ = columns
                    token = column + offset
                    scaled = value * inv_t
                    removed = token == exclude
                    if kind == sampling.TESTED:
                        m, s, d = stats
                        x = jnp.where(valid, scaled, NEG)
                        top = jnp.maximum(m, x)
                        s = s * jnp.exp(m - top) + jnp.where(
                            valid, jnp.exp(x - top), 0.0
                        )
                        d = jnp.maximum(d, jnp.where(removed & valid, scaled, -jnp.inf))
                        stats = (top, s, d)
                    noisy = scaled + sampling.gumbel(key, token)
                    noisy = jnp.where(removed, -jnp.inf, noisy)
                    value = jnp.where(inv_t > 0, noisy, value)
                take = _better(value, best_value)
                best_value = jnp.where(take, value, best_value)
                best_index = jnp.where(take, column, best_index)
            return (best_value, best_index, *stats)

        def run(kind, copy=None):
            """The tile loop of ``kind``, then each row's (max, lowest index)
            and, when ``TESTED``, its local max, sum of exponentials and
            excluded logit ([rows, 1] each; zeros otherwise)."""
            if copy is not None:
                copy.wait()
            init = (
                jnp.full((rows, LANES), -jnp.inf, F32),
                jnp.zeros((rows, LANES), I32),
            )
            if kind == sampling.TESTED:
                init += (
                    jnp.full((rows, LANES), NEG, F32),
                    jnp.zeros((rows, LANES), F32),
                    jnp.full((rows, LANES), -jnp.inf, F32),
                )
            carry = lax.fori_loop(0, spec.tiles, functools.partial(body, kind), init)
            best_value, best_index = _lane_pick(carry[0], carry[1])
            if kind != sampling.TESTED:
                zero = jnp.zeros((rows, 1), F32)
                return best_value, best_index, zero, zero, zero
            m, s, d = carry[2:]
            top = jnp.max(m, axis=1, keepdims=True)
            total = jnp.sum(s * jnp.exp(m - top), axis=1, keepdims=True)
            return best_value, best_index, top, total, jnp.max(d, axis=1, keepdims=True)

        if sample is None:
            best_value, best_index, *stats = run(sampling.GREEDY)
        else:
            table_hbm, mode = sample
            copy = pltpu.make_async_copy(
                table_hbm, refs["smp_rows"], refs["smp_sem"].at[0]
            )

            @pl.when(mode > 0)
            def _():
                copy.start()

            kind = sampling.TESTED if spec.tests else sampling.SAMPLED
            best_value, best_index, *stats = lax.cond(
                mode > 0,
                functools.partial(run, kind, copy),
                functools.partial(run, sampling.GREEDY),
            )
        if spec.logits:
            for tile in range(max(0, spec.tiles - 2), spec.tiles):
                logit_copy(tile, tile % 2).wait()
        if before_exchange is not None:
            before_exchange()
        global_index = best_index + offset
        packet = jnp.where(lane == 0, best_value, global_index.astype(F32))
        if spec.tests:
            for k, stat in enumerate(stats):
                packet = jnp.where(lane == 2 + k, stat, packet)
        best[...] = packet
        gather = collectives.AllGather(
            spec.gather_spec,
            {k[3:]: v for k, v in refs.items() if k.startswith("ag_")},
            self.rank,
        )
        gathered = gather(best[...], slot)
        values = [gathered[r][:, 0:1] for r in range(spec.ranks)]
        indices = [gathered[r][:, 1:2] for r in range(spec.ranks)]
        any_nan = functools_or([jnp.isnan(v) for v in values])
        top = values[0]
        for v in values[1:]:
            top = jnp.maximum(top, jnp.where(jnp.isnan(v), -jnp.inf, v))
        pick = jnp.full((rows, 1), np.float32(2**30), F32)
        for v, i in zip(values, indices):
            hit = (any_nan & jnp.isnan(v)) | (~any_nan & (v == top))
            pick = jnp.minimum(pick, jnp.where(hit, i, np.float32(2**30)))
        if sample is not None and spec.tests:

            def tested(pick):
                """Rows with an acceptance uniform take their excluded token
                when ``log p_T(token) > log u`` (every rank combines the
                ranks' statistics in rank order: identical decisions)."""
                inv_t, _, exclude, u = self._sample_columns()
                tops = [gathered[r][:, 2:3] for r in range(spec.ranks)]
                totals = [gathered[r][:, 3:4] for r in range(spec.ranks)]
                at = gathered[0][:, 4:5]
                for r in range(1, spec.ranks):
                    at = jnp.maximum(at, gathered[r][:, 4:5])
                top = tops[0]
                for t in tops[1:]:
                    top = jnp.maximum(top, t)
                total = totals[0] * jnp.exp(tops[0] - top)
                for t, s in zip(tops[1:], totals[1:]):
                    total = total + s * jnp.exp(t - top)
                lse = top + jnp.log(total)
                test = (inv_t > 0) & (u > 0) & (exclude >= 0)
                accept = test & (at - lse > jnp.log(jnp.where(u > 0, u, 1.0)))
                return jnp.where(accept, exclude.astype(F32), pick)

            pick = lax.cond(sample[1] > 0, tested, lambda p: p, pick)
        ids_out[...] = jnp.broadcast_to(pick.astype(I32), (rows, LANES))


def functools_or(flags):
    out = flags[0]
    for flag in flags[1:]:
        out = out | flag
    return out


# -- standalone wrappers ---------------------------------------------------------------


def head_call(mesh, spec: HeadSpec, *, prefetch: bool = False, interpret=None):
    """``f(iterations, hidden, weight[, table, mode])``: ``hidden``
    [padded_rows, 5120] BF16 and the stock ``weight`` [vocab, 5120] BF16
    replicated (each rank reads its rows in place). Each iteration
    picks the tokens; iteration ``i`` perturbs row 0's hidden by the previous
    pick so the chain depends on every exchange. Returns per rank the ids
    [padded_rows, 128] (and the logits shard with ``spec.logits``). With
    ``prefetch`` the next iteration's first tiles are issued before the
    exchange (the stack issues them behind the final norm). With
    ``spec.sampling`` also ``table`` [padded_rows, 128] int32
    (``sampling.row_table``) and ``mode`` [1] int32 (``sample_mode``)."""
    (axis,) = mesh.axis_names
    names = list(spec.scratch())
    rows = spec.padded_rows

    def kernel(count_ref, *args):
        if spec.sampling:
            mode_ref, hidden_ref, w_hbm, table_hbm, ids_ref, *rest = args
            sample = (table_hbm, mode_ref[0])
        else:
            hidden_ref, w_hbm, ids_ref, *rest = args
            sample = None
        if spec.logits:
            logits_ref, rest = rest[0], rest[1:]
        else:
            logits_ref = None
        refs = dict(zip(names, rest[: len(names)]))
        hidden = rest[len(names)]
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        head = Head(spec, refs, w_hbm, rank, row0=rank * spec.shard)
        hidden[...] = hidden_ref[...]

        if prefetch:
            head.start()

        @pl.loop(0, count_ref[0])
        def _(i):
            if not prefetch:
                head.start()

            def next_tiles():
                @pl.when(i + 1 < count_ref[0])
                def _():
                    head.start()

            head(
                hidden,
                ids_ref,
                logits_ref,
                slot=lax.rem(i, 2),
                before_exchange=next_tiles if prefetch else None,
                sample=sample,
            )

            bump = (ids_ref[0:1, 0:1] & 1).astype(F32) * np.float32(0.0)
            hidden[0:1, 0:LANES] = (hidden[0:1, 0:LANES].astype(F32) + bump).astype(
                BF16
            )

    vmem = pltpu.MemorySpace.VMEM
    out_shape = [jax.ShapeDtypeStruct((rows, LANES), I32)]
    out_specs = [pl.BlockSpec(memory_space=vmem)]
    if spec.logits:
        out_shape.append(jax.ShapeDtypeStruct((rows, spec.shard_padded), F32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    scratch = spec.scratch()
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * (2 if spec.sampling else 1)
        + [pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=pltpu.HBM)]
        + ([pl.BlockSpec(memory_space=pltpu.HBM)] if spec.sampling else []),
        out_specs=out_specs,
        scratch_shapes=[scratch[n] for n in names] + [pltpu.VMEM((rows, HIDDEN), BF16)],
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_head",
    )

    def local(count, hidden, weight, *sample):
        if sample:
            table, mode = sample
            outs = call(count, mode, hidden, weight, table)
        else:
            outs = call(count, hidden, weight)
        return tuple(o[None] for o in outs)

    out_count = 2 if spec.logits else 1
    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(),) * (5 if spec.sampling else 3),
            out_specs=(P(axis),) * out_count,
            check_vma=False,
        )
    )


def embedding_call(spec: EmbeddingSpec, *, first: bool = True, interpret=None):
    """``f(iterations, ids, table, first_table)`` on one core: the packed
    embedding [vocab * 20, 128] uint32 and layer-0 table [vocab / 4 + 1, 128]
    in HBM. Returns (rows [padded_rows, 5120] BF16, first rows [lanes, 128])."""
    names = list(spec.scratch())
    rows = spec.padded_rows

    def kernel(count_ref, ids, table, first_table, out, first_rows, *scratch):
        refs = dict(zip(names, scratch))
        embedding = Embedding(spec, refs)

        @pl.loop(0, count_ref[0])
        def _(i):
            embedding.start(table, ids, first_table if first else None)
            embedding(table, ids, out, first_table if first else None, first_rows)

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
            jax.ShapeDtypeStruct((spec.lanes, LANES), F32),
        ],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[pl.BlockSpec(memory_space=vmem)] * 2,
        scratch_shapes=[spec.scratch()[n] for n in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT, has_side_effects=True
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_embedding",
    )
    return jax.jit(call)
