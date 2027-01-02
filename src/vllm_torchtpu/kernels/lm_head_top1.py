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
"""Vocab-parallel LM head shard at decode row counts, with a fused row top-1.

Computes ``logits = x [m, k] @ w[:, :n]`` (bf16, f32 accumulation) for a head
shard stored hidden-major, ``w [k, n_pad]`` with ``n_pad`` the shard width
``n`` rounded up to 128 lanes (``runner.utils.relayout_lm_heads``), and, over
the bf16 logits, each row's maximum and the first column that attains it,
the pair ``torch.max(logits, dim=-1)`` gives. Columns at or past ``valid``
are vocabulary padding: they read as ``-inf`` in the logits and never win.

At decode the call is a read of the weight shard (128 MB for [8192, 7808]).
The weight stays in HBM and streams through a ring of ``NBUF`` VMEM slots of
``TILE`` columns, in one grid step; each tile is multiplied as it lands
(a plain, untransposed MXU weight push), and the top-1 is folded into the
same pass, so the logits are never read back. Full tiles wholly inside the
logits run in a ``lax.fori_loop`` so program size stays flat in shard width.

Numerics: one dot per tile over the full ``k``, cast once to bf16. The logits
are not bitwise XLA's dot (whose summation order differs); see
``tests/kernels/test_lm_head_top1.py`` for the measured bound. A row whose
logits hold a NaN gets the max and argmax of its non-NaN tiles, where
``torch.max`` returns the NaN; only already broken logits differ.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MAX_M = 128
TILE = 512
NBUF = 3
LANE = 128
# Holds the ring (3 x 8192 x 512 x 2 B = 24 MiB), x and the logits block at
# MAX_M and k = 8192.
VMEM_LIMIT = 48 * 1024 * 1024

_NN = (((1,), (0,)), ((), ()))
# Above any column index, so a min over "index where the max is attained"
# never picks a column that is not one.
_NO_COLUMN = 2**30


def padded_width(n: int) -> int:
    """The stored width of an ``n``-column shard: ``n`` rounded up to 128."""
    return pl.cdiv(n, LANE) * LANE


def supports(m: int, k: int, n: int, with_logits: bool = True) -> bool:
    """Shapes the kernel takes (bf16 operands): ``m <= MAX_M`` rows and a
    lane-multiple ``k``, within the VMEM limit. Monotone in ``m``."""
    return (
        1 <= m <= MAX_M
        and k % LANE == 0
        and _vmem_need(m, k, n, with_logits) <= VMEM_LIMIT
    )


def _vmem_need(m: int, k: int, n: int, with_logits: bool) -> int:
    n_pad = padded_width(n)
    ring = min(NBUF, pl.cdiv(n_pad, TILE)) * k * min(TILE, n_pad) * 2
    logits = 2 * m * n * 2 if with_logits else 0
    return ring + m * k * 2 + logits + (4 << 20)


def _tiles(n_pad: int) -> tuple[tuple[int, int], ...]:
    """(first column, columns) of each weight tile: full tiles, then the
    remainder, a lane multiple."""
    return tuple((s, min(TILE, n_pad - s)) for s in range(0, n_pad, TILE))


def _kernel(valid_ref, x_ref, w_hbm, *refs, n, tiles, nbuf, with_logits):
    if with_logits:
        logits_ref, max_ref, arg_ref, wbuf, sem = refs
    else:
        logits_ref = None
        max_ref, arg_ref, wbuf, sem = refs
    m = x_ref.shape[0]
    valid = valid_ref[0]

    def copy(j, s, c):
        return pltpu.make_async_copy(
            w_hbm.at[:, pl.ds(s, c)],
            wbuf.at[j % nbuf, :, pl.ds(0, c)],
            sem.at[j % nbuf],
        )

    def tile(j, s, c, carry, w):
        """Tile j (columns s:s+c, waited for) folded into the running top-1;
        its first w columns are logits, the rest stored lane padding."""
        best, best_col = carry
        y = jax.lax.dot_general(
            x_ref[...],
            wbuf[j % nbuf, :, pl.ds(0, c)],
            _NN,
            preferred_element_type=jnp.float32,
        )
        col = jax.lax.broadcasted_iota(jnp.int32, (m, c), 1) + s
        y = jnp.where(col < valid, y.astype(jnp.bfloat16), -jnp.inf)
        if logits_ref is not None and w > 0:
            logits_ref[:, pl.ds(s, w)] = y[:, :w]
        y = y.astype(jnp.float32)
        tile_max = jnp.max(y, axis=1, keepdims=True)
        tile_col = jnp.min(
            jnp.where(y == tile_max, col, _NO_COLUMN), axis=1, keepdims=True
        )
        # Strictly greater: on a tie the earlier tile, which holds the lower
        # column, keeps the row.
        better = tile_max > best
        return jnp.where(better, tile_max, best), jnp.where(better, tile_col, best_col)

    for j in range(min(nbuf, len(tiles))):
        copy(j, *tiles[j]).start()
    carry = (
        jnp.full((m, 1), -jnp.inf, jnp.float32),
        jnp.zeros((m, 1), jnp.int32),
    )
    # A loop, not unrolled code: program size, which the program's start pays
    # for, stays flat in the shard width. Its tiles are full and wholly inside
    # the logits, and each refills its slot with another loop tile.
    looped = max(0, min(n // TILE, len(tiles)) - nbuf)

    def body(j, carry):
        s = pl.multiple_of(j * TILE, TILE)
        copy(j, s, TILE).wait()
        carry = tile(j, s, TILE, carry, TILE)
        refill = pl.multiple_of(s + nbuf * TILE, TILE)
        copy(j + nbuf, refill, TILE).start()
        return carry

    carry = jax.lax.fori_loop(0, looped, body, carry)
    # The last tiles, straight-line: the remainder tile and any tile reaching
    # into the stored lane padding take static shapes.
    for j in range(looped, len(tiles)):
        s, c = tiles[j]
        copy(j, s, c).wait()
        carry = tile(j, s, c, carry, max(0, min(c, n - s)))
        if j + nbuf < len(tiles):
            copy(j + nbuf, *tiles[j + nbuf]).start()
    max_ref[...], arg_ref[...] = carry


@functools.cache
def _build(m: int, k: int, n: int, with_logits: bool, interpret: bool):
    tiles = _tiles(padded_width(n))
    nbuf = min(NBUF, len(tiles))
    top1_shape = [
        jax.ShapeDtypeStruct((m, 1), jnp.float32),
        jax.ShapeDtypeStruct((m, 1), jnp.int32),
    ]
    top1_specs = [pl.BlockSpec((m, 1), lambda g, v: (0, 0))] * 2
    if with_logits:
        out_shape = [jax.ShapeDtypeStruct((m, n), jnp.bfloat16), *top1_shape]
        out_specs = [pl.BlockSpec((m, n), lambda g, v: (0, 0)), *top1_specs]
    else:
        out_shape, out_specs = top1_shape, top1_specs
    kernel = functools.partial(
        _kernel,
        n=n,
        tiles=tiles,
        nbuf=nbuf,
        with_logits=with_logits,
    )
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((m, k), lambda g, v: (0, 0), pipeline_mode=pl.Buffered(1)),
                # The weight stays in HBM; the kernel copies its tiles.
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=out_specs,
            scratch_shapes=[
                pltpu.VMEM((nbuf, k, tiles[0][1]), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((nbuf,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"lm_head_top1{'_logits' if with_logits else ''}_m{m}_k{k}_n{n}",
    )


def lm_head_top1(
    valid: jax.Array,
    x: jax.Array,
    w: jax.Array,
    n: int,
    with_logits: bool,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Row top-1 of ``x @ w[:, :n]`` over the first ``valid[0]`` columns.

    Args:
      valid: int32 ``[1]``, the number of real (non-padding) columns.
      x: ``[m, k]`` bf16 hidden states, ``m <= MAX_M``.
      w: ``[k, padded_width(n)]`` bf16 LM head shard, hidden-major.
      n: the shard's vocabulary width.
      with_logits: also return the ``[m, n]`` bf16 logits (padding at -inf).
      interpret: run the kernel body on the host, for tests without a TPU.

    Returns:
      ``(logits, max, argmax)`` with ``with_logits``, else ``(max, argmax)``:
      ``max`` f32 ``[m, 1]`` (a bf16 value), ``argmax`` int32 ``[m, 1]``, the
      first shard-local column attaining it.
    """
    m, k = x.shape
    if (
        not supports(m, k, n, with_logits)
        or x.dtype != jnp.bfloat16
        or w.dtype != x.dtype
        or w.shape != (k, padded_width(n))
    ):
        raise ValueError(
            f"lm_head_top1 does not take x {x.shape} {x.dtype}, "
            f"w {w.shape} {w.dtype}, n {n}"
        )
    return tuple(_build(m, k, n, with_logits, interpret)(valid, x, w))
