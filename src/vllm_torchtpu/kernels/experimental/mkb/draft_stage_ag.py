# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage (S6b): the DSpark drafter's small TP all-gather as a stage of a parent kernel.

The served call: with TPU_TP_PALLAS_SMALL_ALL_GATHER=1 the drafter's fc runs column-parallel
(models/minimax_m3/dspark.py `_column_parallel`: each rank multiplies the aux states by 1/tp of fc's columns) and
joins the column blocks with `pallas_all_reduce.tp_all_gather(part, dim=-1)`, which runs the armed op
`pallas::tp_all_gather_small` = `tp_all_reduce.all_gather_small(part, rank, n)`: a [m, 128] view of the rank's
block (zero padded), one barrier round over every rank, one remote DMA of the view to every peer, n - 1 waits. The
torch side then concatenates the n blocks along the columns.

The stage runs that body (`all_gather_small(..., parts=True)`) under stage.run. Its barrier round (signal every
rank, wait n) runs on a REGULAR semaphore of the parent (tp_all_reduce.GATHER_BARRIER_OVERRIDE), not the call's
barrier semaphore, so a parent with other barrier-owning stages needs no collective id for it and no other stage
can consume its signal. The body only moves bytes (DMA and one VMEM copy), so the stage is bitwise to the served
call.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar
from vllm_torchtpu.kernels.experimental.mkb import stage


def ag_parts(x: jax.Array, rank: jax.Array, n: int) -> dict:
    """Body, scalars (rank [1]), VMEM input ([m, 128] view of x), out_shape ([n * m, 128]) and scratch of one
    served `all_gather_small(x, rank, n)` call. Call under shard_map (x: this rank's block)."""
    return tar.all_gather_small(x, rank, n, parts=True)


def ag_run(parts: dict, rank_ref, x_ref, o_ref, barrier):
    """Inside a parent: one gather of `x_ref` (the [m, 128] view, VMEM) into `o_ref` ([n * m, 128], VMEM) with its
    barrier round on `barrier` (a REGULAR semaphore ref of the parent, the same scratch address on every rank, owned
    by this stage)."""
    tar.GATHER_BARRIER_OVERRIDE[0] = barrier
    try:
        stage.run(parts["kern"], [x_ref], [o_ref], parts["scratch"], lead=(rank_ref,))
    finally:
        tar.GATHER_BARRIER_OVERRIDE[0] = None


def ag_standalone(parts: dict, *, interpret=False) -> jax.Array:
    """A gridless parent around the stage (tests, AOT): VMEM input, VMEM output [n * m, 128], no collective id."""
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def parent(rank_ref, x_ref, o_ref, barrier):
        ag_run(parts, rank_ref, x_ref, o_ref, barrier)

    return pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[vmem], out_specs=vmem,
            scratch_shapes=[pltpu.SemaphoreType.REGULAR(())]),
        out_shape=parts["out_shape"],
        compiler_params=pltpu.CompilerParams(collective_id=None),
        interpret=interpret,
        name="mkb_draft_all_gather",
    )(*parts["scalars"], *parts["inputs"])


def gather_rows(x: jax.Array, rank: jax.Array, n: int, *, interpret=False) -> jax.Array:
    """The stage form of `all_gather_small(x, rank, n)`: [n * rows, ...], the n ranks' x in rank order."""
    out = ag_standalone(ag_parts(x, rank, n), interpret=interpret)
    return tar.gather_unview(out, x.shape, n)


def column_join(gathered: jax.Array, shape: tuple, n: int) -> jax.Array:
    """`tp_all_gather(part, dim=-1)`'s torch tail on the gathered rows: the n [T, cols] blocks joined along the
    columns -> [T, n * cols] (the drafter's fc output)."""
    blocks = gathered.reshape(n, *shape)
    return jnp.concatenate([blocks[i] for i in range(n)], axis=-1)
