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
"""GLM DCP fold with one copy of each source page on the wire.

Under the fold (``glm_dcp_fold``) source rank ``r = d + D*q`` ships its page
j to destination group j of DCP shard d, landing slot q. Shard d is held by
the decode TP ranks ``d + D*l`` for ``l < TP / D`` (its lanes). When the
producer's DCP size S equals the decode's TP size, the lanes of a shard are
exactly its g = S / D slots, and lane q of shard d is decode rank r: the
source rank's own index. So each source page can go to one decode rank
alone, the control's rank-to-rank transfer, and the g lanes of a shard
exchange their slots over ICI inside the fold program.

Per pool, the fold program here gathers the lane's own slot of each group
(one landing block a group), all-gathers the slots over the lane axis of the
``(lane, DCP)`` mesh so every lane holds all g slots of each group in slot
order, permutes them as ``glm_dcp_fold.fold_pages_jax`` does, and writes the
g target pages of each group on every lane. One donating op a pool; the
exchanged slots are temporaries.

Raiden's transfer names one destination block list for every destination
unit, so every lane lands its page of group j in the same block id, the
group's ``land[0]`` (``glm_dcp_fold.plan_fold_load`` with ``lane_wire``):
the block of the group's first page when that page is a target, else one
scratch block. On the rank of lane q that block holds slot q.

The mesh is the engine's DCP mesh (``distributed/dcp.py``): axes
``(LANE_AXIS, DCP_AXIS)``, positions numbered by global rank, so rank
``l * D + d`` sits at ``(l, d)``. Every operand is passed under
``PartitionSpec(LANE_AXIS)``, the form the engine's DCP ops use with the DCP
axis: dim 0 split over the lanes, nominally replicated over the DCP axis, and
each rank passes its own block (torch_tpu takes one mesh axis a dimension).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
from collections.abc import Sequence
from typing import Any

import numpy as np

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf

LANE_AXIS = "dcp_lane"
DCP_AXIS = "dcp"

# The operands of a lane op after its pool, in order.
LANE_OPERANDS = ("num_land", "land", "iota", "num_writes", "src", "dst")


# ---------------------------------------------------------------------------
# Batches (host side).
# ---------------------------------------------------------------------------


def build_lane_fold_batch(
    fold: int, groups: Sequence[gf.FoldGroup], bucket: int
) -> gf.FoldBatch:
    """The operands of ``groups`` padded to ``bucket`` groups, the same on
    every lane.

    ``land`` holds one block a group, its ``land[0]``, where each lane holds
    its own slot; the scatter writes all ``fold`` target pages of each group,
    as ``glm_dcp_fold.build_fold_batches`` does.
    """
    if len(groups) > bucket:
        raise ValueError(f"{len(groups)} groups exceed a bucket of {bucket}")
    land = np.zeros(bucket, dtype=np.int32)
    src = np.zeros(fold * bucket, dtype=np.int32)
    dst = np.zeros(fold * bucket, dtype=np.int32)
    writes = 0
    for index, group in enumerate(groups):
        if len(group.land) != fold or len(group.out) != fold:
            raise ValueError(f"group {group} is not {fold} wide")
        if group.land[0] < 0:
            raise ValueError(f"group {group} has no landing block")
        land[index] = group.land[0]
        for h, block in enumerate(group.out):
            if block == gf.NO_TARGET:
                continue
            src[writes] = fold * index + h
            dst[writes] = block
            writes += 1
    return gf.FoldBatch(
        groups=bucket,
        num_land=len(groups),
        land=land,
        num_writes=writes,
        src=src,
        dst=dst,
    )


def build_lane_fold_batches(
    fold: int, groups: Sequence[gf.FoldGroup]
) -> list[gf.FoldBatch]:
    """Cuts a step's groups into bucketed lane programs, as
    ``glm_dcp_fold.build_fold_batches`` cuts them."""
    largest = gf.FOLD_GROUP_BUCKETS[-1]
    return [
        build_lane_fold_batch(
            fold,
            groups[start : start + largest],
            gf.fold_group_bucket(len(groups[start : start + largest])),
        )
        for start in range(0, len(groups), largest)
    ]


# ---------------------------------------------------------------------------
# The device fold (inside shard_map).
# ---------------------------------------------------------------------------


def exchange_slots(own: Any) -> Any:
    """``[lanes, G, *page]`` from each lane's ``[G, *page]``: entry q is lane
    q's slots, on every lane."""
    import jax

    return jax.lax.all_gather(own, LANE_AXIS, axis=0, tiled=False)


def _slots_to_staging(slots: Any) -> Any:
    """``[L, G, *page]`` slots to ``[G * L, *page]`` landing order (group,
    then slot), the staging ``fold_pages_jax`` reads."""
    import jax.numpy as jnp

    lanes, groups = slots.shape[:2]
    return jnp.swapaxes(slots, 0, 1).reshape(lanes * groups, *slots.shape[2:])


def lane_fold_pool_jax(
    pool: Any,
    num_land: Any,
    land: Any,
    iota: Any,
    num_writes: Any,
    src: Any,
    dst: Any,
    *,
    kind: str,
    geom: gf.FoldGeometry,
    interpret: bool = False,
) -> Any:
    """Folds one pool in place on one rank, inside shard_map over the lane axis.

    The lane's own slots are read into fresh staging before the exchange,
    and every target is written after it, so a group whose landing block is
    one of its targets folds in place.
    """
    own = gf.gather_rows(pool, num_land, land, iota, land.shape[0], interpret=interpret)
    folded = gf.fold_pages_jax(_slots_to_staging(exchange_slots(own)), kind, geom)
    return gf.scatter_rows_into(folded, pool, num_writes, src, dst, interpret=interpret)


# ---------------------------------------------------------------------------
# Step tables (host side). A lane batch rides in the fold's step table
# (glm_dcp_fold.pack_fold_table): its land list is one block a group, src and
# dst ``fold`` entries a group. Its bucket-only operands are
# ``glm_dcp_fold.fold_constants(1, device)``, whose iota[b] is 0 .. b - 1.
# ---------------------------------------------------------------------------


def lane_fold_row_operands(row: Any, iota: Any, fold: int) -> tuple[Any, ...]:
    """A lane program's operands, in ``LANE_OPERANDS`` order, from its flat
    table row and its bucket's ``iota``. The cuts are static for a bucket."""
    b = iota.shape[0]
    n = fold * b
    return (
        row[0:1],
        row[2 : 2 + b],
        iota,
        row[1:2],
        row[2 + b : 2 + b + n],
        row[2 + b + n : 2 + b + 2 * n],
    )


def select_lane_fold_operands(table: Any, row: Any, iota: Any, fold: int):
    """Row ``row`` (a one-element int32 tensor) of a step table, cut into the
    lane op's operands. The program runs this inside its graph."""
    import torch

    flat = torch.index_select(table, 0, row).reshape(-1)
    return lane_fold_row_operands(flat, iota, fold)


def lane_fold_constants(device: Any) -> gf.FoldConstants:
    """The lane programs' bucket-only operands: ``iota[b]`` is ``0 .. b - 1``
    (one landing block a group) and ``rows`` the step-table rows."""
    return gf.fold_constants(1, device)


# ---------------------------------------------------------------------------
# torch_tpu wrapper.
# ---------------------------------------------------------------------------


@functools.cache
def _lane_pool_fold_op(
    form: gf.PoolForm, geom: gf.FoldGeometry, mesh: Any, chained: bool = False
):
    """The donating lane-exchange fold op of one pool form.

    ``chained`` returns its ``num_land`` operand only once the pool is
    written (an optimization barrier), so a program that passes it to the
    next pool's op holds one pool's exchanged slots at a time.
    """
    import jax
    import torch
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    if tuple(mesh.axis_names) != (LANE_AXIS, DCP_AXIS):
        raise ValueError(f"mesh axes {mesh.axis_names} are not {(LANE_AXIS, DCP_AXIS)}")
    if mesh.shape[LANE_AXIS] != geom.fold:
        raise ValueError(
            f"the mesh has {mesh.shape[LANE_AXIS]} lanes, the fold {geom.fold} slots"
        )
    spec = P(LANE_AXIS)
    in_specs = (spec,) * (1 + len(LANE_OPERANDS))
    out_specs = (spec, spec)

    def body(pool, num_land, land, iota, num_writes, src, dst):
        new_pool = lane_fold_pool_jax(
            pool,
            num_land,
            land,
            iota,
            num_writes,
            src,
            dst,
            kind=form.kind,
            geom=geom,
        )
        if chained:
            new_pool, num_land = jax.lax.optimization_barrier((new_pool, num_land))
        return new_pool, num_land

    def fn(*args):
        return tuple(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            )(*args)
        )

    fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(
                name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
            )
            for name in ("pool", *LANE_OPERANDS)
        ],
        return_annotation=tuple[jax.Array, jax.Array],
    )

    def fake(pool, num_land, land, iota, num_writes, src, dst):
        del land, iota, num_writes, src, dst
        return torch.empty_like(pool), torch.empty_like(num_land)

    shape = "x".join(map(str, form.page_shape))
    # The same name on every rank: hash() of strings is salted per process.
    digest = hashlib.sha1(repr(geom).encode()).hexdigest()[:12]
    name = (
        f"pallas::glm_dcp_fold_lanes_{form.kind}_{shape}_{form.dtype}"
        f"_g{geom.fold}{'_chained' if chained else ''}_{digest}"
    )
    return sharded_jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
        donate_argnums=(0,),
        fake=fake,
    )


@functools.cache
def _lane_fold_step_program(
    forms: tuple[gf.PoolForm, ...], geom: gf.FoldGeometry, mesh: Any, chained: bool
):
    """One compiled program folding every pool of a rank with the lane
    exchange, its operands cut from a step table inside the graph. Each pool
    is donated to its op and written back with ``copy_``, as in
    ``glm_dcp_fold._fold_program``; torch.compile specializes it per bucket
    (the length of ``iota``). ``chained`` feeds each op's ``num_land`` result
    to the next op."""
    from vllm_torchtpu.compilation.decorators import tpu_compile

    ops = [_lane_pool_fold_op(form, geom, mesh, chained) for form in forms]
    gf._raise_recompile_limit()
    fold = geom.fold

    @tpu_compile
    def run(pools, table, row, iota):
        num_land, *rest = select_lane_fold_operands(table, row, iota, fold)
        marker = num_land
        for pool, op in zip(pools, ops):
            new_pool, marker = op(pool, marker if chained else num_land, *rest)
            pool.copy_(new_pool)
        return marker

    return run


def lane_fold_step_program(
    forms: Sequence[gf.PoolForm],
    geom: gf.FoldGeometry,
    mesh: Any,
    chained: bool = False,
):
    """The compiled lane-exchange fold program over pools of these forms.

    Called as ``program(pools, table, consts.rows[i], consts.iota[bucket])``
    for the i-th batch of an uploaded table (``lane_fold_constants``), on
    every lane of the mesh at once.
    """
    return _lane_fold_step_program(tuple(forms), geom, mesh, chained)


def run_lane_fold_batches(
    pools: Sequence[Any],
    forms: Sequence[gf.PoolForm],
    geom: gf.FoldGeometry,
    mesh: Any,
    batches: Sequence[gf.FoldBatch],
) -> list[Any]:
    """Enqueues the lane batches' folds over every pool, one table upload for
    every ``FOLD_TABLE_ROWS`` batches; returns one marker a batch. Every lane
    of the mesh must enqueue the same batches in the same order."""
    device = pools[0].device
    consts = lane_fold_constants(device)
    program = lane_fold_step_program(forms, geom, mesh)
    markers = []
    for start in range(0, len(batches), gf.FOLD_TABLE_ROWS):
        chunk = batches[start : start + gf.FOLD_TABLE_ROWS]
        table = gf.upload_fold_table(geom.fold, chunk, device)
        for index, batch in enumerate(chunk):
            markers.append(
                program(
                    list(pools), table, consts.rows[index], consts.iota[batch.groups]
                )
            )
    return markers


def precompile_lane_folds(
    pools: Sequence[Any],
    forms: Sequence[gf.PoolForm],
    geom: gf.FoldGeometry,
    mesh: Any,
) -> list[Any]:
    """Compiles the lane program at every bucket on quiescent pools, on every
    lane at once (the programs exchange over the lane axis).

    Each run reads block 0 and writes no rows, which leaves every block
    untouched. Returns one marker a bucket.
    """
    batches = [
        gf.FoldBatch(
            groups=bucket,
            num_land=0,
            land=np.zeros(bucket, dtype=np.int32),
            num_writes=0,
            src=np.zeros(geom.fold * bucket, dtype=np.int32),
            dst=np.zeros(geom.fold * bucket, dtype=np.int32),
        )
        for bucket in gf.FOLD_GROUP_BUCKETS
    ]
    return run_lane_fold_batches(pools, forms, geom, mesh, batches)
