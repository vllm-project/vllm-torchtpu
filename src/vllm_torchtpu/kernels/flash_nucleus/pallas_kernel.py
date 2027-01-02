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
"""Shard monoid computed by a Pallas kernel fused with the LM-head matmul.

Logits are produced one weight tile at a time and folded into the per-lane
monoid state while still in VMEM, so the ``[batch, shard_vocab]`` logits are
never written to HBM.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

from vllm_torchtpu.kernels.flash_nucleus.common import (
    INT32_MAX,
    LANE_WIDTH,
    MASKED_LOGIT,
    FlashNucleusConfig,
    ShardMonoid,
    lm_head_matmul,
    postprocess_logits,
)

_SUBLANE_WIDTH = 8
# Widest vocab tile; measured faster than 512 and 2048 on LM-head shapes, also
# when the last tile is partly masked.
_MAX_VOCAB_BLOCK = 1024
# Largest row block by matmul itemsize. A float32 matmul measured about 20%
# slower with 512 rows than with 256; a bfloat16 one is fastest with 512.
_MAX_ROW_BLOCK = {2: 512, 4: 256}
# A weight tile of at most VMEM / 16 leaves room for its second DMA buffer
# next to the logits tile and the monoid state.
_WEIGHT_TILE_VMEM_DIVISOR = 16
# Share of VMEM the estimated buffers may fill; the rest is for the
# temporaries Mosaic allocates.
_VMEM_BUDGET_FRACTION = 0.70
_VMEM_LIMIT_FRACTION = 0.875
_SUPPORTED_DTYPE_PAIRS = frozenset(
    {
        (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)),
        (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)),
        (jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)),
    }
)


class BlockSizes(NamedTuple):
    rows: int
    vocab: int
    hidden: int


def is_pallas_supported(
    x_dtype: DTypeLike, weight_dtype: DTypeLike, hidden_size: int
) -> bool:
    """Whether ``shard_monoid_pallas`` handles this LM head shard."""
    return (
        jnp.dtype(x_dtype),
        jnp.dtype(weight_dtype),
    ) in _SUPPORTED_DTYPE_PAIRS and hidden_size % LANE_WIDTH == 0


def _require_supported(x: jax.Array, weight: jax.Array) -> None:
    if not is_pallas_supported(x.dtype, weight.dtype, x.shape[1]):
        raise ValueError(
            f"unsupported LM head: x {x.dtype} {x.shape}, weight {weight.dtype} "
            f"{weight.shape}"
        )


def _vmem_bytes(
    blocks: BlockSizes,
    hidden_size: int,
    x_itemsize: int,
    weight_itemsize: int,
    k_lane: int,
) -> int:
    """Estimated VMEM held by the kernel's buffers for ``blocks``."""
    weight_tiles = 2 * blocks.vocab * blocks.hidden * weight_itemsize
    x_tiles = 2 * blocks.rows * blocks.hidden * x_itemsize
    # bfloat16 hidden states paired with a float32 weight are cast to float32 in VMEM.
    cast_tile = blocks.rows * blocks.hidden * 4 if x_itemsize < weight_itemsize else 0
    # The logits tile, plus the partial-sum tile when hidden is split.
    logits_tiles = (
        (2 if blocks.hidden < hidden_size else 1) * blocks.rows * blocks.vocab * 4
    )
    lane_plane = blocks.rows * LANE_WIDTH * 4
    # inv_temp, double buffered, plus per-stripe temporaries.
    inputs_and_temps = 6 * lane_plane
    # max, sum, dropped and k_lane (logit, column) pairs.
    state = 2 * (3 + 2 * k_lane) * lane_plane
    return weight_tiles + x_tiles + cast_tile + logits_tiles + inputs_and_temps + state


def select_block_sizes(
    batch_size: int,
    hidden_size: int,
    shard_vocab: int,
    x_itemsize: int,
    weight_itemsize: int,
    k_lane: int,
    vmem_capacity_bytes: int,
) -> BlockSizes:
    """Picks tile sizes for the kernel from the shapes and the VMEM budget.

    The vocab block is ``_MAX_VOCAB_BLOCK`` columns, or the whole shard
    rounded up to ``LANE_WIDTH`` when it is narrower (halved if that at least
    doubles a narrow hidden block). It need not divide ``shard_vocab``: the
    last tile extends past the vocabulary and the kernel masks the extra
    columns like padding. The hidden block is the largest divisor of
    ``hidden_size`` keeping a weight tile within
    ``vmem_capacity_bytes // _WEIGHT_TILE_VMEM_DIVISOR``; the row block is the
    largest whose estimated buffers fit ``_VMEM_BUDGET_FRACTION`` of VMEM,
    capped by ``_MAX_ROW_BLOCK`` for the matmul operand itemsize.
    """
    max_weight_tile = max(
        LANE_WIDTH * LANE_WIDTH * weight_itemsize,
        vmem_capacity_bytes // _WEIGHT_TILE_VMEM_DIVISOR,
    )
    hidden_lanes = hidden_size // LANE_WIDTH

    def hidden_block(vocab_block: int) -> int:
        max_lanes = max(
            1, max_weight_tile // (vocab_block * weight_itemsize * LANE_WIDTH)
        )
        lanes = max(
            n
            for n in range(1, hidden_lanes + 1)
            if hidden_lanes % n == 0 and n <= max_lanes
        )
        return lanes * LANE_WIDTH

    vocab = min(_MAX_VOCAB_BLOCK, -(-shard_vocab // LANE_WIDTH) * LANE_WIDTH)
    hidden = hidden_block(vocab)
    # A full-width vocab block that forces a narrow hidden block loses to one
    # half as wide with at least twice the hidden block.
    if vocab == _MAX_VOCAB_BLOCK and hidden < 512:
        half = _MAX_VOCAB_BLOCK // 2
        if hidden_block(half) >= 2 * hidden:
            vocab, hidden = half, hidden_block(half)

    budget = int(vmem_capacity_bytes * _VMEM_BUDGET_FRACTION)
    max_rows = next(
        (
            rows
            for rows in (512, 256, 128, 64, 32, 16)
            if rows <= _MAX_ROW_BLOCK[max(x_itemsize, weight_itemsize)]
            and _vmem_bytes(
                BlockSizes(rows, vocab, hidden),
                hidden_size,
                x_itemsize,
                weight_itemsize,
                k_lane,
            )
            <= budget
        ),
        _SUBLANE_WIDTH,
    )
    padded_batch = -(-batch_size // _SUBLANE_WIDTH) * _SUBLANE_WIDTH
    # Split the batch into equal row blocks no larger than max_rows.
    num_blocks = -(-padded_batch // max_rows)
    rows = -(-padded_batch // (num_blocks * _SUBLANE_WIDTH)) * _SUBLANE_WIDTH
    return BlockSizes(rows, vocab, hidden)


def shard_monoid_pallas(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    num_padding: jax.Array,
    *,
    config: FlashNucleusConfig,
) -> ShardMonoid:
    """Pallas counterpart of ``shard_monoid_xla(project_logits(x, weight), ...)``.

    Raises:
      ValueError: ``is_pallas_supported`` rejects the head.
    """
    _require_supported(x, weight)
    hidden_size = x.shape[1]
    shard_vocab = weight.shape[1] if config.weight_transposed else weight.shape[0]
    vmem_capacity = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    blocks = select_block_sizes(
        x.shape[0],
        hidden_size,
        shard_vocab,
        x.dtype.itemsize,
        weight.dtype.itemsize,
        config.k_lane,
        vmem_capacity,
    )
    return lane_monoid_pallas(
        x,
        weight,
        inv_temp,
        num_padding,
        config=config,
        blocks=blocks,
        vmem_limit_bytes=int(vmem_capacity * _VMEM_LIMIT_FRACTION),
    )


def lane_monoid_pallas(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    num_padding: jax.Array,
    *,
    config: FlashNucleusConfig,
    blocks: BlockSizes,
    vmem_limit_bytes: int | None = None,
    interpret: bool = False,
) -> ShardMonoid:
    """Runs the fused kernel with explicit tile sizes.

    The kernel keeps one monoid per (row, lane) in its output buffers, which
    stay resident while the grid walks the vocab tiles of a row block. The
    lanes of each row are merged here afterwards.
    """
    batch, hidden_size = x.shape
    shard_vocab = weight.shape[1] if config.weight_transposed else weight.shape[0]
    _require_supported(x, weight)
    block_rows, block_vocab, block_hidden = blocks
    assert block_rows % _SUBLANE_WIDTH == 0
    assert block_vocab % LANE_WIDTH == 0
    assert block_hidden % LANE_WIDTH == 0 and hidden_size % block_hidden == 0

    k_lane = config.k_lane
    num_row_blocks = -(-batch // block_rows)
    num_vocab_blocks = -(-shard_vocab // block_vocab)
    num_hidden_blocks = hidden_size // block_hidden
    stripes_per_block = block_vocab // LANE_WIDTH
    splits_hidden = num_hidden_blocks > 1
    lane_shape = (block_rows, LANE_WIDTH)

    row_padding = num_row_blocks * block_rows - batch

    def per_lane(per_row: jax.Array, pad_value: float | int) -> jax.Array:
        padded = jnp.pad(per_row, (0, row_padding), constant_values=pad_value)
        return jnp.broadcast_to(padded[:, None], (padded.shape[0], LANE_WIDTH))

    num_tokens = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    inputs = [
        jnp.pad(x, ((0, row_padding), (0, 0))),
        weight,
        per_lane(inv_temp, 1.0),
        num_tokens.reshape(1),
    ]

    def fold_tile(logits, vocab_block, inv_temp_ref, num_tokens_ref, state):
        """Folds one ``[block_rows, block_vocab]`` logits tile into the state."""
        max_ref, sum_ref, dropped_ref, cand_logit_ref, cand_col_ref = state
        logits = postprocess_logits(logits, config)
        inv_t = inv_temp_ref[...]
        tile_start = vocab_block * block_vocab
        lane = lax.broadcasted_iota(jnp.int32, lane_shape, 1)
        masked = jnp.full(lane_shape, MASKED_LOGIT, jnp.float32)

        @pl.when(vocab_block == 0)
        def _():
            max_ref[...] = masked
            sum_ref[...] = jnp.zeros(lane_shape, jnp.float32)
            dropped_ref[...] = masked
            cand_logit_ref[...] = jnp.full(
                cand_logit_ref.shape, MASKED_LOGIT, jnp.float32
            )
            cand_col_ref[...] = jnp.full(cand_col_ref.shape, -1, jnp.int32)

        def fold(*, has_padding: bool) -> None:
            columns = [
                tile_start + s * LANE_WIDTH + lane for s in range(stripes_per_block)
            ]
            stripes = [
                logits[:, s * LANE_WIDTH : (s + 1) * LANE_WIDTH]
                for s in range(stripes_per_block)
            ]
            is_token: list[jax.Array] = []
            if has_padding:
                is_token = [column < num_tokens_ref[0] for column in columns]
                stripes = [
                    jnp.where(token, stripe, masked)
                    for token, stripe in zip(is_token, stripes)
                ]

            # Online softmax: rescale the running sum to the new maximum.
            old_max = max_ref[...]
            new_max = old_max
            for stripe in stripes:
                new_max = jnp.maximum(new_max, stripe)
            total = sum_ref[...] * jnp.exp((old_max - new_max) * inv_t)
            for s, stripe in enumerate(stripes):
                term = jnp.exp((stripe - new_max) * inv_t)
                if has_padding:
                    term = jnp.where(is_token[s], term, jnp.float32(0.0))
                total = total + term
            max_ref[...] = new_max
            sum_ref[...] = total

            # Insert each stripe into the lane's sorted candidates; whatever
            # falls off the end raises the bound on dropped logits.
            cand_logits = [
                cand_logit_ref[:, k * LANE_WIDTH : (k + 1) * LANE_WIDTH]
                for k in range(k_lane)
            ]
            cand_cols = [
                cand_col_ref[:, k * LANE_WIDTH : (k + 1) * LANE_WIDTH]
                for k in range(k_lane)
            ]
            dropped = dropped_ref[...]
            for stripe, column in zip(stripes, columns):
                for k in range(k_lane):
                    wins = stripe > cand_logits[k]
                    stripe, cand_logits[k] = (
                        jnp.where(wins, cand_logits[k], stripe),
                        jnp.where(wins, stripe, cand_logits[k]),
                    )
                    column, cand_cols[k] = (
                        jnp.where(wins, cand_cols[k], column),
                        jnp.where(wins, column, cand_cols[k]),
                    )
                dropped = jnp.maximum(dropped, stripe)
            for k in range(k_lane):
                cand_logit_ref[:, k * LANE_WIDTH : (k + 1) * LANE_WIDTH] = cand_logits[
                    k
                ]
                cand_col_ref[:, k * LANE_WIDTH : (k + 1) * LANE_WIDTH] = cand_cols[k]
            dropped_ref[...] = dropped

        # Only the tile holding the end of the vocabulary pays for masking.
        tile_is_full = tile_start + block_vocab <= num_tokens_ref[0]
        pl.when(tile_is_full)(lambda: fold(has_padding=False))
        pl.when(~tile_is_full)(lambda: fold(has_padding=True))

    def kernel(x_ref, weight_ref, inv_temp_ref, num_tokens_ref, *refs):
        state = refs[:5]
        partial = lm_head_matmul(
            x_ref[...], weight_ref[...], weight_transposed=config.weight_transposed
        )
        vocab_block = pl.program_id(1)
        if not splits_hidden:
            fold_tile(partial, vocab_block, inv_temp_ref, num_tokens_ref, state)
            return
        acc_ref = refs[5]
        hidden_block = pl.program_id(2)

        @pl.when(hidden_block == 0)
        def _():
            acc_ref[...] = partial

        @pl.when((hidden_block > 0) & (hidden_block < num_hidden_blocks - 1))
        def _():
            acc_ref[...] += partial

        @pl.when(hidden_block == num_hidden_blocks - 1)
        def _():
            fold_tile(
                acc_ref[...] + partial,
                vocab_block,
                inv_temp_ref,
                num_tokens_ref,
                state,
            )

    def row_index(*grid_index: int) -> tuple[int, int]:
        return grid_index[0], 0

    if splits_hidden:
        grid = (num_row_blocks, num_vocab_blocks, num_hidden_blocks)
        x_spec = pl.BlockSpec((block_rows, block_hidden), lambda m, v, k: (m, k))
        weight_spec = (
            pl.BlockSpec((block_hidden, block_vocab), lambda m, v, k: (k, v))
            if config.weight_transposed
            else pl.BlockSpec((block_vocab, block_hidden), lambda m, v, k: (v, k))
        )
        scratch_shapes = [pltpu.VMEM((block_rows, block_vocab), jnp.float32)]
    else:
        grid = (num_row_blocks, num_vocab_blocks)
        x_spec = pl.BlockSpec((block_rows, hidden_size), lambda m, v: (m, 0))
        weight_spec = (
            pl.BlockSpec((hidden_size, block_vocab), lambda m, v: (0, v))
            if config.weight_transposed
            else pl.BlockSpec((block_vocab, hidden_size), lambda m, v: (v, 0))
        )
        scratch_shapes = []

    lane_spec = pl.BlockSpec(lane_shape, row_index)
    cand_spec = pl.BlockSpec((block_rows, k_lane * LANE_WIDTH), row_index)
    in_specs = [x_spec, weight_spec, lane_spec, pl.BlockSpec(memory_space=pltpu.SMEM)]
    padded_batch = num_row_blocks * block_rows
    lane_out = (padded_batch, LANE_WIDTH)
    cand_out = (padded_batch, k_lane * LANE_WIDTH)
    out_shape = [
        jax.ShapeDtypeStruct(lane_out, jnp.float32),  # lane max
        jax.ShapeDtypeStruct(lane_out, jnp.float32),  # lane sum of exp
        jax.ShapeDtypeStruct(lane_out, jnp.float32),  # largest dropped logit
        jax.ShapeDtypeStruct(cand_out, jnp.float32),  # candidate logits
        jax.ShapeDtypeStruct(cand_out, jnp.int32),  # candidate columns
    ]
    out_specs = [lane_spec, lane_spec, lane_spec, cand_spec, cand_spec]

    outputs = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",) + ("arbitrary",) * (len(grid) - 1),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name="flash_nucleus_lane_monoid",
    )(*inputs)
    lane_max, lane_sum, lane_dropped, cand_logits, cand_cols = (
        out[:batch] for out in outputs
    )

    max_logit = jnp.max(lane_max, axis=-1)
    rescale = jnp.exp((lane_max - max_logit[:, None]) * inv_temp[:, None])
    cand_ids = jnp.where(cand_cols >= 0, cand_cols, -1)
    # Each lane's best candidate is its lowest-id maximum.
    lane_best_logits, lane_best_ids = (
        cand_logits[:, :LANE_WIDTH],
        cand_ids[:, :LANE_WIDTH],
    )
    greedy_id = jnp.min(
        jnp.where(
            (lane_best_logits == max_logit[:, None]) & (lane_best_ids >= 0),
            lane_best_ids,
            INT32_MAX,
        ),
        axis=-1,
    )
    return ShardMonoid(
        max_logit=max_logit,
        sum_exp=jnp.sum(lane_sum * rescale, axis=-1),
        theta=jnp.max(lane_dropped, axis=-1),
        greedy_id=greedy_id,
        cand_logits=cand_logits,
        cand_ids=cand_ids,
    )
