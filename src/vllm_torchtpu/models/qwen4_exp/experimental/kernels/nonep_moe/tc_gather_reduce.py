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
"""TensorCore gather-reduce of packed MoE expert rows (TPU_MOE_NONEP_COMBINE_TC_SHARE).

out[t] = sum over valid r of w[t, r] * x[indices[t * topk + r]] over gmm_v2 pack_out
rows, summed in f32 in route order from +0.0 and rounded to bf16. The SparseCore
combine (ragged_gather_reduce_v3) adds each destination's valid routes in the same
order from the same +0.0, so the output bits are the same. An invalid route's row is
fetched (it may be an unwritten GMM row) but not added. Each route row is one
HBM->VMEM DMA; the next token block's rows are fetched while this block is summed.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOKEN_BLOCK = 32
# The route indices ride in SMEM (scalar prefetch); past this the SparseCore does all.
MAX_ROUTES = 1 << 16


def max_routes() -> int:
    """MAX_ROUTES, capped so the int32 indices take at most a quarter of SMEM."""
    return min(MAX_ROUTES, pltpu.get_tpu_info().smem_capacity_bytes // 16)


def supports(hidden: int, topk: int) -> bool:
    """Whether the kernel lowers for this row width and top-k: lane-aligned halves
    and a double-buffered route-row scratch within a quarter of VMEM."""
    info = pltpu.get_tpu_info()
    half = hidden // 2
    scratch = 2 * topk * TOKEN_BLOCK * half * 4
    return (
        hidden % 2 == 0
        and half % info.num_lanes == 0
        and scratch <= info.vmem_capacity_bytes // 4
    )


def _kernel(idx_ref, x_hbm, w_ref, valid_ref, out_ref, buf, sem, *, topk):
    i = pl.program_id(0)
    half = x_hbm.shape[1]

    def fetch(block, slot):
        for t in range(TOKEN_BLOCK):
            for r in range(topk):
                row = idx_ref[(block * TOKEN_BLOCK + t) * topk + r]
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(row, 1)], buf.at[slot, r, pl.ds(t, 1)], sem.at[slot]
                ).start()

    @pl.when(i == 0)
    def _():
        fetch(0, 0)

    @pl.when(i + 1 < pl.num_programs(0))
    def _():
        fetch(i + 1, (i + 1) % 2)

    slot = i % 2
    # One wait for the whole slot: the DMA semaphore counts bytes.
    pltpu.make_async_copy(buf.at[1 - slot], buf.at[slot], sem.at[slot]).wait()
    w = w_ref[...]
    valid = valid_ref[...] != 0
    acc_hi = jnp.zeros((TOKEN_BLOCK, half), jnp.float32)
    acc_lo = jnp.zeros((TOKEN_BLOCK, half), jnp.float32)
    for r in range(topk):
        # word j = bits(col j) << 16 | bits(col j + hidden / 2)
        v = buf[slot, r]
        hi = jax.lax.bitcast_convert_type(v & jnp.uint32(0xFFFF0000), jnp.float32)
        lo = jax.lax.bitcast_convert_type(v << 16, jnp.float32)
        keep = valid[:, r : r + 1]
        acc_hi = jnp.where(keep, acc_hi + hi * w[:, r : r + 1], acc_hi)
        acc_lo = jnp.where(keep, acc_lo + lo * w[:, r : r + 1], acc_lo)
    out_ref[:, :half] = acc_hi.astype(out_ref.dtype)
    out_ref[:, half:] = acc_lo.astype(out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("topk",))
def tc_gather_reduce(
    x: jax.Array, indices: jax.Array, weights: jax.Array, valid: jax.Array, *, topk: int
) -> jax.Array:
    """x: uint32 [rows, hidden / 2] (gmm_v2 pack_out); indices, weights, valid:
    [tokens * topk], indices in [0, rows), tokens a multiple of TOKEN_BLOCK.
    Returns bf16 [tokens, hidden]."""
    assert x.dtype == jnp.uint32, x.dtype
    tokens = indices.shape[0] // topk
    assert tokens % TOKEN_BLOCK == 0 and indices.shape[0] <= max_routes(), (
        tokens,
        indices.shape,
    )
    half = x.shape[1]
    return pl.pallas_call(
        functools.partial(_kernel, topk=topk),
        out_shape=jax.ShapeDtypeStruct((tokens, 2 * half), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(tokens // TOKEN_BLOCK,),
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec((TOKEN_BLOCK, topk), lambda i, idx: (i, 0)),
                pl.BlockSpec((TOKEN_BLOCK, topk), lambda i, idx: (i, 0)),
            ],
            out_specs=pl.BlockSpec((TOKEN_BLOCK, 2 * half), lambda i, idx: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, topk, TOKEN_BLOCK, half), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        # Sequential grid: step i fetches step i + 1's rows. The row indices are routing
        # output (in range); the per-DMA bounds checks would double the issue cost.
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True
        ),
        name="tc_gather_reduce_packed",
    )(
        indices.astype(jnp.int32),
        x,
        weights.astype(jnp.float32).reshape(tokens, topk),
        valid.astype(jnp.int32).reshape(tokens, topk),
    )
