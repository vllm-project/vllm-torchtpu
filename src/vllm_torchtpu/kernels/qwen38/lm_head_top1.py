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
"""Greedy top-1 of h against one vocab shard of lm_head: the shard streams through a
VMEM ring tile by tile (one HBM pass); only a running (max, argmax) per row is kept."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38.config import BF16, F32

TV = 1152  # vocab rows per tile (5.9 MB bf16 at H = 2560)
NSLOT = 3  # tile ring, NSLOT - 1 in flight (a BlockSpec double buffer: ~2.4 TB/s)
NSPLIT = 2  # DMAs per tile
_VMEM_LIMIT = 48 * 2**20


def _kernel(
    base_ref,
    h_ref,
    w_hbm,
    val_ref,
    idx_ref,
    w_v,
    sems,
    *,
    tv: int,
    vocab: int,
    bf16_logits: bool,
) -> None:
    j = pl.program_id(0)
    nt = pl.num_programs(0)

    def copies(t: jax.Array | int) -> list:
        s = t % NSLOT
        sub = tv // NSPLIT
        return [
            pltpu.make_async_copy(
                w_hbm.at[pl.ds(t * tv + k * sub, sub)],
                w_v.at[s, pl.ds(k * sub, sub)],
                sems.at[s, k],
            )
            for k in range(NSPLIT)
        ]

    @pl.when(j == 0)
    def _():
        for t in range(NSLOT - 1):
            for c in copies(t):
                c.start()

    @pl.when(j + NSLOT - 1 < nt)
    def _():
        for c in copies(j + NSLOT - 1):
            c.start()

    for c in copies(j):
        c.wait()
    lg = jax.lax.dot_general(
        h_ref[...],
        w_v[j % NSLOT],
        (((1,), (1,)), ((), ())),
        preferred_element_type=F32,
    )
    if bf16_logits:
        lg = lg.astype(BF16).astype(F32)
    col = base_ref[0] + j * tv + jax.lax.broadcasted_iota(jnp.int32, lg.shape, 1)
    lg = jnp.where(col < vocab, lg, -jnp.inf)
    m = jnp.max(lg, axis=1, keepdims=True)
    i = jnp.min(
        jnp.where(lg == m, col, jnp.iinfo(jnp.int32).max), axis=1, keepdims=True
    )

    @pl.when(j == 0)
    def _():
        val_ref[...] = m
        idx_ref[...] = i

    @pl.when(j > 0)
    def _():
        take = m > val_ref[...]  # strict: an earlier tile (lower ids) keeps ties
        val_ref[...] = jnp.where(take, m, val_ref[...])
        idx_ref[...] = jnp.where(take, i, idx_ref[...])


def shard_top1(
    h: jax.Array, w: jax.Array, base: jax.Array, vocab: int, bf16_logits: bool
) -> tuple[jax.Array, jax.Array]:
    """h [T, H] bf16, w [V_shard, H] bf16 whose row r is token base + r; tokens >= vocab
    are padding. Returns (max logit f32 [T], its token id int32 [T], lowest on ties);
    bf16_logits rounds the logits to bf16 first."""
    t, hd = h.shape
    if w.shape[0] % TV or w.shape[1] != hd:
        raise ValueError(f"shard_top1: w {w.shape} not [k * {TV}, {hd}]")
    out = pl.BlockSpec((t, 1), lambda j, b: (0, 0))
    val, idx = pl.pallas_call(
        functools.partial(_kernel, tv=TV, vocab=vocab, bf16_logits=bf16_logits),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(w.shape[0] // TV,),
            in_specs=[
                pl.BlockSpec((t, hd), lambda j, b: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[out, out],
            scratch_shapes=[
                pltpu.VMEM((NSLOT, TV, hd), w.dtype),
                pltpu.SemaphoreType.DMA((NSLOT, NSPLIT)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((t, 1), F32),
            jax.ShapeDtypeStruct((t, 1), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
            disable_bounds_checks=True,
        ),
        name="lm_head_top1",
    )(jnp.reshape(base, (1,)).astype(jnp.int32), h, w)
    return val[:, 0], idx[:, 0]
