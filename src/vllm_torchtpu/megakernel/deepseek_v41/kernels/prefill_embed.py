# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Embedding rows of a rank's window stripe (layout ``own``).

Rank ``k`` owns window rows ``[k Ro, (k + 1) Ro)``. Per tile of ``tile``
rows the decode program's :class:`head.Embedding` reads each row's 20
lines of the packed table (``head.pack_embedding``, every rank's copy) and,
with ``first_table``, the row's layer-0 first-boundary values
(``head.pack_first_table``), and the tile goes to HBM: ``out [Ro, 5120]``
BF16 (the stock embedding rows, bit for bit) and ``first_rows [Ro, 128]``
FP32 (lanes 0..31). Padding rows (id -1 in the window) read token 0.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import head, prefill_build

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
HIDDEN = head.HIDDEN
LANES = 128


@dataclasses.dataclass(frozen=True)
class EmbedSpec:
    """``rows`` stripe rows per rank (a multiple of ``tile``)."""

    rows: int
    tile: int = 64
    first: bool = True

    def __post_init__(self):
        if self.rows % self.tile or self.tile % 16:
            raise ValueError(f"{self.rows} rows in tiles of 16-row multiples")

    @property
    def embedding(self) -> head.EmbeddingSpec:
        return head.EmbeddingSpec(rows=self.tile)

    def scratch(self) -> dict[str, Any]:
        out = {"emb_" + k: v for k, v in self.embedding.scratch().items()}
        out["rows_out"] = pltpu.VMEM((self.tile, HIDDEN), BF16)
        out["first_out"] = pltpu.VMEM((self.embedding.lanes, LANES), F32)
        out["ids"] = pltpu.SMEM((self.tile,), I32)
        out["sem"] = pltpu.SemaphoreType.DMA(())
        return out


def embed_stripe(
    spec: EmbedSpec, ids, table, first_table, out, first_rows, refs
) -> None:
    """``ids`` SMEM [rows] (this rank's window rows' token ids, < 0 for
    padding); ``table`` / ``first_table`` HBM packed tables; ``out`` HBM
    [rows, 5120] BF16, ``first_rows`` HBM [rows, 128] FP32."""
    emb = head.Embedding(
        spec.embedding, {k[4:]: v for k, v in refs.items() if k.startswith("emb_")}
    )
    t = spec.tile
    first = first_table if spec.first else None

    @pl.loop(0, spec.rows // t)
    def _(i):
        base = i * t
        for r in range(t):
            refs["ids"][r] = jnp.maximum(ids[base + r], 0)
        emb.start(table, refs["ids"], first)
        emb(
            table,
            refs["ids"],
            refs["rows_out"],
            first,
            refs["first_out"] if spec.first else None,
        )
        copies = [
            pltpu.make_async_copy(
                refs["rows_out"],
                out.at[pl.ds(pl.multiple_of(base, 16), t)],
                refs["sem"],
            )
        ]
        if spec.first:
            copies.append(
                pltpu.make_async_copy(
                    refs["first_out"].at[pl.ds(0, t)],
                    first_rows.at[pl.ds(pl.multiple_of(base, 16), t)],
                    refs["sem"],
                )
            )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()


def embed_kernel(spec: EmbedSpec, *, interpret=None):
    """One rank's ``pallas_call``: ``f(ids [rows], table, first_table)`` ->
    (``[rows, 5120]`` BF16, ``[rows, 128]`` FP32)."""
    scratch = spec.scratch()
    names = list(scratch)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)

    def kernel(ids, table, first_table, out, first_rows, *rest):
        refs = dict(zip(names, rest))
        embed_stripe(spec, ids, table, first_table, out, first_rows, refs)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((spec.rows, HIDDEN), BF16),
            jax.ShapeDtypeStruct((spec.rows, LANES), F32),
        ),
        in_specs=[smem, hbm, hbm],
        out_specs=(hbm, hbm),
        scratch_shapes=[scratch[n] for n in names],
        compiler_params=prefill_build.compiler_params(),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_prefill_embed_r{spec.rows}",
    )


def embed_call(mesh, spec: EmbedSpec):
    """Standalone over ``mesh``: ``f(ids, table, first_table)`` with ``ids``
    [ranks * rows] int32 (rank ``k``'s stripe at block ``k``), the packed
    tables replicated -> (``[ranks * rows, 5120]``, ``[ranks * rows, 128]``)."""
    (axis,) = mesh.axis_names
    call = embed_kernel(spec)
    return prefill_build.jit(
        jax.shard_map(
            call,
            mesh=mesh,
            in_specs=(P(axis), P(), P()),
            out_specs=(P(axis), P(axis)),
            check_vma=False,
        )
    )
