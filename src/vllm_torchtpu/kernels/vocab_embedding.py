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
"""A vocabulary-parallel embedding shard's lookup in one TensorCore kernel.

A bf16 table's rows are packed in pairs in its tiles, and on a v6e with the
pinned `libtpu` a DMA moves whole 32-bit sublanes (observed), so the kernel
views the table in HBM as `u32 [V / 2, D]` (row `2p` in the low halves,
`2p + 1` in the high ones) and copies each token's row pair to the output
block's row by its own DMA. The token's half is then widened to f32 exactly
and rounded back. A token outside the shard's `[start, end)` vocabulary range
reads pair 0 and is zeroed, as vLLM's `VocabParallelEmbedding` masks it
before the all-reduce over the shards.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

# A tile's sublanes: `num_sublanes` of every chip in `pltpu.get_tpu_info`.
_SUBLANES = 8


def _kernel(ids_smem, bounds_smem, ids_ref, table_hbm, out_ref, pairs, sem, *, block):
    base = pl.program_id(0) * block
    start, end = bounds_smem[0], bounds_smem[1]
    num_tokens = ids_smem.shape[0]
    table_pairs = table_hbm.bitcast(jnp.uint32)  # [V / 2, D]

    def copy(t, pair):
        return pltpu.make_async_copy(
            table_pairs.at[pl.ds(pair, 1)], pairs.at[pl.ds(t, 1)], sem
        )

    def issue(t, carry):
        token_id = ids_smem[jnp.minimum(base + t, num_tokens - 1)]
        local = token_id - start
        row = jnp.where((local >= 0) & (token_id < end), local, 0)
        copy(t, row // 2).start()
        return carry

    def wait(t, carry):
        copy(t, 0).wait()
        return carry

    # Unrolled, the scalar core issued the row DMAs faster in timings on a
    # v6e.
    lax.fori_loop(0, block, issue, 0, unroll=8)
    lax.fori_loop(0, block, wait, 0, unroll=8)
    ids = ids_ref[...]  # [block, 1]
    words = pairs[...]
    odd = ((ids - start) & 1) == 1
    bits = jnp.where(odd, words & jnp.uint32(0xFFFF0000), words << 16)
    rows = pltpu.bitcast(bits, jnp.float32)
    valid = (ids >= start) & (ids < end)
    out_ref[...] = jnp.where(valid, rows, 0.0).astype(out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("block_tokens",))
def vocab_embedding(
    ids: jax.Array,
    table: jax.Array,
    bounds: jax.Array,
    *,
    block_tokens: int = 256,
) -> jax.Array:
    """This shard's embedding rows, zero for tokens outside its vocabulary.

    Args:
        ids: `[T]` int32 token ids.
        table: `[V_shard, D]` bf16 embedding table shard, `V_shard` even.
        bounds: `[2]` int32: the shard's first and past-the-end token ids.
        block_tokens: tokens per grid step, a multiple of 8.

    Returns:
        `[T, D]` bf16.
    """
    (num_tokens,) = ids.shape
    vocab, dim = table.shape
    assert ids.dtype == bounds.dtype == jnp.int32, (ids.dtype, bounds.dtype)
    assert table.dtype == jnp.bfloat16 and vocab % 2 == 0, table.shape
    assert bounds.shape == (2,), bounds.shape
    assert block_tokens % _SUBLANES == 0, block_tokens
    block = min(block_tokens, num_tokens)
    out_shape = jax.ShapeDtypeStruct((num_tokens, dim), table.dtype)
    return pl.pallas_call(
        functools.partial(_kernel, block=block),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(num_tokens, block),),
            in_specs=[
                pl.BlockSpec((block, 1), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((block, dim), lambda i, *_: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((block, dim), jnp.uint32),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        out_shape=out_shape,
        # Each token's DMA copies the u32 row that packs a pair of rows; the
        # ids come in twice (SMEM and VMEM).
        cost_estimate=estimate(
            bytes_accessed=num_tokens * dim * 4 + nbytes(ids, ids, bounds, out_shape)
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="vocab_embedding",
    )(ids, bounds, ids.reshape(num_tokens, 1), table)
