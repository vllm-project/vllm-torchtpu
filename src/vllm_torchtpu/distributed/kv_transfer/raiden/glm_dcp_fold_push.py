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
"""GLM DCP fold under the lane wire, its lanes exchanged by Pallas remote DMA.

Under the lane wire (``glm_dcp_fold_lanes``) lane q of a DCP shard lands its
slot of every group in the group's ``land[0]`` block, the block of the group's
first target page (one scratch block in a head group). Per pool, every lane
at once, the fold program here runs three kernels:

1. copy-out: each lane copies its landed slot of every group out of the pool
   into a temp of the program (``own``, ``[G, *page]`` in HBM), a local DMA a
   page. The pool is read only.
2. exchange: after a barrier across the shard's lanes, each lane pushes
   ``own`` into the receive temp (``recv``, ``[G * lanes, *page]``, slot q of
   group g at row ``g * lanes + q``) of its peers by remote DMA and into its
   own by a local DMA, then waits for its sends and for the pages it
   receives. Peers are addressed by logical device id, the global rank
   ``lane * D + d`` of the engine's DCP mesh (``distributed/dcp.py``).
3. placement: the four received slots of each group are permuted into its
   target pages (``glm_dcp_fold``'s mapping) and written into the donated
   pool by the Pallas DMA scatter.

The exchange reads and writes only program temps, and only the placement
writes the pool, after the exchange's waits; so a group whose landing block
is its first target page folds in place, a head group's prefix page is never
written, and the pool is no operand of the communicating kernel.

The placement's permutation, per pool form (``default_placement``): ``"xla"``,
the transpose of ``glm_dcp_fold.fold_pages_jax``, for pages of one token a
row (nope); ``"rows"``, row moves and a half-row lane roll that keep the
128-word rows whole, for pages of two interleave runs a row (packed rope);
``"mxu"``, one matmul of the pages' bytes in bf16 with the fold's one-hot
permutation, exact for byte values, for token-minor pages (SAL indexer).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_lanes as gl

LANE_AXIS = gl.LANE_AXIS
DCP_AXIS = gl.DCP_AXIS

# The operands of a push op after its pool, in order: the lane op's, then the
# rank's (lane, DCP) coordinates.
PUSH_OPERANDS = (*gl.LANE_OPERANDS, "coords")

PLACEMENTS = ("xla", "rows", "mxu")


def _two_runs_a_row(form: gf.PoolForm, geom: gf.FoldGeometry) -> bool:
    rows = form.page_shape[0]
    return (
        form.kind == gf.TOKEN_MAJOR
        and len(form.page_shape) == 2
        and geom.page_tokens % rows == 0
        and geom.page_tokens // rows == 2 * geom.interleave
        and geom.fold % 2 == 0
        and form.page_shape[1] % 2 == 0
    )


def default_placement(form: gf.PoolForm, geom: gf.FoldGeometry) -> str:
    """The placement a pool form folds with (see the module docstring)."""
    if form.kind == gf.TOKEN_MINOR:
        return "mxu"
    return "rows" if _two_runs_a_row(form, geom) else "xla"


def placement_of(
    placement: Mapping[str, str] | None, form: gf.PoolForm, geom: gf.FoldGeometry
) -> str:
    """``placement[form.kind]`` when given, else the form's default."""
    choice = (placement or {}).get(form.kind) or default_placement(form, geom)
    if choice not in PLACEMENTS:
        raise ValueError(f"placement {choice!r} is not one of {PLACEMENTS}")
    if choice == "mxu" and form.kind != gf.TOKEN_MINOR:
        raise ValueError("the mxu placement folds byte pages (token-minor) only")
    if choice == "rows" and not _two_runs_a_row(form, geom):
        raise ValueError(
            f"the rows placement folds pages of two interleave runs a row; "
            f"got {form.page_shape}"
        )
    return choice


# ---------------------------------------------------------------------------
# Kernels (inside shard_map).
# ---------------------------------------------------------------------------


def _push_kernel(
    num_ref,
    coords_ref,
    own_ref,
    recv_ref,
    send_sem,
    recv_sem,
    copy_sem,
    *,
    lanes: int,
    dcp_size: int,
    barrier: bool,
    chunks: int,
):
    """Pushes own[g] into recv[g * lanes + lane] on every lane of the shard,
    each page as ``chunks`` DMAs of equal row ranges."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    num = num_ref[0]
    lane, dcp = coords_ref[0], coords_ref[1]
    rows = own_ref.shape[1] // chunks

    def peer(step: int) -> dict[str, Any]:
        return {
            "device_id": lax.rem(lane + step, lanes) * dcp_size + dcp,
            "device_id_type": pl.DeviceIdType.LOGICAL,
        }

    def src(g, c: int):
        return own_ref.at[pl.ds(g, 1), pl.ds(c * rows, rows)]

    def dst(g, c: int):
        return recv_ref.at[pl.ds(g * lanes + lane, 1), pl.ds(c * rows, rows)]

    def remote(g, step: int, c: int):
        return pltpu.make_async_remote_copy(
            src_ref=src(g, c),
            dst_ref=dst(g, c),
            send_sem=send_sem,
            recv_sem=recv_sem,
            **peer(step),
        )

    def local(g, c: int):
        return pltpu.make_async_copy(src(g, c), dst(g, c), copy_sem)

    # num is the same on every lane of the shard (one step table for all), so
    # a program without groups skips the barrier on every lane alike.
    @pl.when(num > 0)
    def _exchange():
        if barrier:
            # A peer's recv is written only once that peer has entered this
            # kernel, past any earlier op still reading the same memory.
            sem = pltpu.get_barrier_semaphore()
            for step in range(1, lanes):
                pl.semaphore_signal(sem, 1, **peer(step))
            pl.semaphore_wait(sem, lanes - 1)

        @pl.loop(0, num)
        def _start(g):
            for c in range(chunks):
                local(g, c).start()
                for step in range(1, lanes):
                    remote(g, step, c).start()

        @pl.loop(0, num)
        def _wait(g):
            for c in range(chunks):
                local(g, c).wait()
                for step in range(1, lanes):
                    copy = remote(g, step, c)
                    copy.wait_send()
                    copy.wait_recv()


def exchange_push(
    own: Any,
    num_land: Any,
    coords: Any,
    *,
    lanes: int,
    dcp_size: int,
    barrier: bool = True,
    chunks: int = 1,
    interpret: bool = False,
) -> Any:
    """``[G * lanes, *page]`` from each lane's ``[G, *page]``: row
    ``g * lanes + q`` is lane q's slot of group g, on every lane of the shard.
    Rows of groups at or past ``num_land[0]`` are left unwritten. A page goes
    as ``chunks`` DMAs (a divisor of its leading dimension)."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if own.shape[1] % chunks:
        raise ValueError(f"{chunks} chunks do not divide a page of {own.shape[1:]}")
    kernel = functools.partial(
        _push_kernel, lanes=lanes, dcp_size=dcp_size, barrier=barrier, chunks=chunks
    )
    groups = own.shape[0]
    params = (
        pltpu.CompilerParams(collective_id=0) if barrier else pltpu.CompilerParams()
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((groups * lanes, *own.shape[1:]), own.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[pltpu.SemaphoreType.DMA] * 3,
        ),
        compiler_params=params,
        interpret=gf._interpret_params(interpret),
        name="glm_dcp_fold_push",
    )(num_land, coords, own)


@functools.cache
def _fold_one_hot_order(geom: gf.FoldGeometry) -> np.ndarray:
    """``order[h * P + t]``: the flat landing token (slot * P + s) that
    destination page h's slot t takes (``glm_dcp_fold.fold_token_order``)."""
    return np.ascontiguousarray(gf.fold_token_order(geom).reshape(-1), dtype=np.int32)


def fold_token_minor_mxu(staging: Any, geom: gf.FoldGeometry) -> Any:
    """``glm_dcp_fold.fold_pages_jax`` for token-minor byte pages as one
    matmul: the bytes in bf16 (exact for 0..255) times the fold's one-hot
    permutation of a group's ``fold * P`` landing tokens, accumulated in f32,
    which keeps every byte exact (one nonzero product a sum)."""
    import jax.numpy as jnp

    g, page = geom.fold, geom.page_tokens
    n = staging.shape[0]
    groups = n // g
    page_shape = staging.shape[1:]
    if page_shape[-1] != page:
        raise ValueError(f"token-minor page {page_shape} must end in {page} tokens")
    order = jnp.asarray(_fold_one_hot_order(geom))
    # one_hot[(q, s), (h, t)] = 1 where destination (h, t) takes landing (q, s).
    one_hot = (jnp.arange(g * page, dtype=jnp.int32)[:, None] == order[None, :]).astype(
        jnp.bfloat16
    )
    x = staging.reshape(groups, g, *page_shape).astype(jnp.bfloat16)
    y = jnp.einsum(
        "gq...s,qsht->gh...t",
        x,
        one_hot.reshape(g, page, g, page),
        preferred_element_type=jnp.float32,
    )
    return y.astype(staging.dtype).reshape(n, *page_shape)


def fold_two_runs_a_row(staging: Any, geom: gf.FoldGeometry) -> Any:
    """``glm_dcp_fold.fold_pages_jax`` for token-major pages of two interleave
    runs a row (packed rope ``[P / 8, words]`` at interleave 4), keeping every
    row whole.

    Destination page h takes run ``fold * k + q`` from slot q's run
    ``MM * h + k``. With ``q = 2b + ct`` and ``k = 2a + cs`` that is
    destination row ``fold * a + (fold / 2) * cs + b``, half ct, from slot q's
    row ``(MM / 2) * h + a``, half cs: per destination row one half from each
    of slots 2b and 2b + 1, both the same half cs of their row, moved by a
    lane roll of half a row.
    """
    import jax.numpy as jnp

    g = geom.fold
    n, rows, width = staging.shape
    groups = n // g
    s = staging.reshape(groups, g // 2, 2, g, geom.chunk_run // 2, width)
    a, b = s[:, :, 0], s[:, :, 1]
    low = jnp.arange(width) < width // 2
    half = width // 2
    t0 = jnp.where(low, a, jnp.roll(b, half, axis=-1))
    t1 = jnp.where(low, jnp.roll(a, -half, axis=-1), b)
    # [G, b, h, a, cs, words] -> [G, h, a, cs, b, words]
    t = jnp.transpose(jnp.stack([t0, t1], axis=-2), (0, 2, 3, 4, 1, 5))
    return t.reshape(n, rows, width)


def push_fold_pool_jax(
    pool: Any,
    num_land: Any,
    land: Any,
    iota: Any,
    num_writes: Any,
    src: Any,
    dst: Any,
    coords: Any,
    *,
    kind: str,
    geom: gf.FoldGeometry,
    dcp_size: int,
    placement: str = "xla",
    barrier: bool = True,
    chunks: int = 1,
    interpret: bool = False,
) -> Any:
    """Folds one pool in place on one rank, inside shard_map over the lane
    axis, with the lanes' slots exchanged by remote DMA."""
    own = gf.gather_rows(pool, num_land, land, iota, land.shape[0], interpret=interpret)
    recv = exchange_push(
        own,
        num_land,
        coords,
        lanes=geom.fold,
        dcp_size=dcp_size,
        barrier=barrier,
        chunks=chunks,
        interpret=interpret,
    )
    if placement == "mxu":
        folded = fold_token_minor_mxu(recv, geom)
    elif placement == "rows":
        folded = fold_two_runs_a_row(recv, geom)
    else:
        folded = gf.fold_pages_jax(recv, kind, geom)
    return gf.scatter_rows_into(folded, pool, num_writes, src, dst, interpret=interpret)


# ---------------------------------------------------------------------------
# torch_tpu wrapper.
# ---------------------------------------------------------------------------


@functools.cache
def _push_pool_fold_op(
    form: gf.PoolForm,
    geom: gf.FoldGeometry,
    mesh: Any,
    placement: str,
    chained: bool,
    barrier: bool,
    chunks: int,
):
    """The donating remote-DMA fold op of one pool form.

    ``chained`` returns its ``num_land`` operand only once the pool is
    written (an optimization barrier), so a program that passes it to the
    next pool's op holds one pool's temps at a time.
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
    dcp_size = int(mesh.shape[DCP_AXIS])
    spec = P(LANE_AXIS)
    in_specs = (spec,) * (1 + len(PUSH_OPERANDS))
    out_specs = (spec, spec)

    def body(pool, num_land, land, iota, num_writes, src, dst, coords):
        new_pool = push_fold_pool_jax(
            pool,
            num_land,
            land,
            iota,
            num_writes,
            src,
            dst,
            coords,
            kind=form.kind,
            geom=geom,
            dcp_size=dcp_size,
            placement=placement,
            barrier=barrier,
            chunks=chunks,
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
            for name in ("pool", *PUSH_OPERANDS)
        ],
        return_annotation=tuple[jax.Array, jax.Array],
    )

    def fake(pool, num_land, land, iota, num_writes, src, dst, coords):
        del land, iota, num_writes, src, dst, coords
        return torch.empty_like(pool), torch.empty_like(num_land)

    shape = "x".join(map(str, form.page_shape))
    # The same name on every rank: hash() of strings is salted per process.
    digest = hashlib.sha1(repr((geom, dcp_size)).encode()).hexdigest()[:12]
    name = (
        f"pallas::glm_dcp_fold_push_{form.kind}_{shape}_{form.dtype}_g{geom.fold}"
        f"_{placement}{'_chained' if chained else ''}"
        f"{'' if barrier else '_nobarrier'}{f'_c{chunks}' if chunks > 1 else ''}"
        f"_{digest}"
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
def _push_fold_step_program(
    forms: tuple[gf.PoolForm, ...],
    geom: gf.FoldGeometry,
    mesh: Any,
    placements: tuple[str, ...],
    chained: bool,
    barrier: bool,
    chunks: int,
):
    """One compiled program folding every pool of a rank with the push
    exchange, its operands cut from a step table inside the graph. Each pool
    is donated to its op and written back with ``copy_``, as in
    ``glm_dcp_fold._fold_program``; torch.compile specializes it per bucket
    (the length of ``iota``)."""
    import torch

    ops = [
        _push_pool_fold_op(
            form,
            geom,
            mesh,
            placement,
            chained,
            barrier,
            chunks if form.page_shape[0] % chunks == 0 else 1,
        )
        for form, placement in zip(forms, placements, strict=True)
    ]
    gf._raise_recompile_limit()
    fold = geom.fold

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run(pools, table, row, iota, coords):
        num_land, *rest = gl.select_lane_fold_operands(table, row, iota, fold)
        marker = num_land
        for pool, op in zip(pools, ops):
            new_pool, marker = op(pool, marker if chained else num_land, *rest, coords)
            pool.copy_(new_pool)
        return marker

    return run


@dataclasses.dataclass(frozen=True)
class PushFoldProgram:
    """The compiled push fold program bound to this rank's (lane, DCP)
    coordinates; called as the lane program is,
    ``program(pools, table, consts.rows[i], consts.iota[bucket])``."""

    run: Any
    coords: Any

    def __call__(self, pools, table, row, iota):
        return self.run(pools, table, row, iota, self.coords)


@functools.cache
def push_coords(rank: int, dcp_size: int, device: Any) -> Any:
    """This rank's ``[lane, dcp]`` as an int32 device tensor; rank ``l * D + d``
    of the DCP mesh is lane l of shard d."""
    import torch

    lane, dcp = divmod(int(rank), int(dcp_size))
    return torch.tensor([lane, dcp], dtype=torch.int32).to(device)


def push_fold_step_program(
    forms: Sequence[gf.PoolForm],
    geom: gf.FoldGeometry,
    mesh: Any,
    rank: int,
    device: Any,
    *,
    placement: Mapping[str, str] | None = None,
    chained: bool = True,
    barrier: bool = True,
    chunks: int = 1,
) -> PushFoldProgram:
    """The compiled push fold program over pools of these forms, for the
    global rank ``rank`` of the DCP mesh. A page whose leading dimension
    ``chunks`` divides goes as that many DMAs."""
    placements = tuple(placement_of(placement, form, geom) for form in forms)
    run = _push_fold_step_program(
        tuple(forms), geom, mesh, placements, chained, barrier, chunks
    )
    dcp_size = int(mesh.shape[DCP_AXIS])
    return PushFoldProgram(run=run, coords=push_coords(rank, dcp_size, device))


def run_push_fold_batches(
    program: PushFoldProgram,
    pools: Sequence[Any],
    fold: int,
    batches: Sequence[gf.FoldBatch],
) -> list[Any]:
    """Enqueues the lane batches' folds over every pool, one table upload for
    every ``FOLD_TABLE_ROWS`` batches; returns one marker a batch. Every lane
    of the mesh must enqueue the same batches in the same order."""
    device = pools[0].device
    consts = gl.lane_fold_constants(device)
    markers = []
    for start in range(0, len(batches), gf.FOLD_TABLE_ROWS):
        chunk = batches[start : start + gf.FOLD_TABLE_ROWS]
        table = gf.upload_fold_table(fold, chunk, device)
        for index, batch in enumerate(chunk):
            markers.append(
                program(
                    list(pools), table, consts.rows[index], consts.iota[batch.groups]
                )
            )
    return markers


def precompile_push_folds(
    program: PushFoldProgram, pools: Sequence[Any], fold: int
) -> list[Any]:
    """Compiles the push program at every bucket on quiescent pools, on every
    lane at once.

    Each run lands no group, so it reads no row, exchanges nothing and
    writes no row, which leaves every block untouched. Returns one marker a
    bucket.
    """
    batches = [
        gf.FoldBatch(
            groups=bucket,
            num_land=0,
            land=np.zeros(bucket, dtype=np.int32),
            num_writes=0,
            src=np.zeros(fold * bucket, dtype=np.int32),
            dst=np.zeros(fold * bucket, dtype=np.int32),
        )
        for bucket in gf.FOLD_GROUP_BUCKETS
    ]
    return run_push_fold_batches(program, pools, fold, batches)
