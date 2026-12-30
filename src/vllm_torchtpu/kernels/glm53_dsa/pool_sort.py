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
"""Pallas kernel for :func:`kpool.pack_pools` on decode rows: mask, then sort.

A bitonic network over each row's ``P`` pool ids, for at most 8 rows. The ids
are transposed so rows sit on lanes: lane ``r + 8 * g`` holds row ``r``'s ids
``[g * P / 2, (g + 1) * P / 2)``, spread over 8 sublanes and ``P / 16`` vregs.
The network sorts by the index ``u = vreg + n * sublane + 8 * n * group``
(``n`` vregs), so its strides below ``n`` pair whole vregs (no data movement),
the next three are sublane rotations and the largest is one lane rotation.
A strided re-read of the result puts ``u`` back in lane order.

Integer min/max of the same values, so the output equals the XLA sort.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.glm53_dsa import kpool

_LANES = 128
_SUBLANES = 8
# Lane groups per row. With one, P = 512 ids take 64 vregs and spill the
# register file; with two they take 32; four would move more of the network's
# stages onto lane rotations.
_GROUPS = 2
MAX_ROWS = _SUBLANES
# Widths the tests run: powers of two from 256 to 1024.
_WIDTHS = (2 * _LANES, 4 * _LANES, 8 * _LANES)


def supports(rows: int, width: int) -> bool:
    """Whether :func:`pack_pools` takes ``[rows, width]`` pool ids."""
    return 0 < rows <= MAX_ROWS and width in _WIDTHS


def _pack_pools_kernel(positions_ref, ids_ref, out_ref, stage_ref, *, kpool_size: int):
    rows, width = ids_ref.shape
    span = width // _GROUPS
    vregs = span // _SUBLANES
    lanes = _SUBLANES * _GROUPS

    sublane = jax.lax.broadcasted_iota(jnp.int32, (_SUBLANES, _LANES), 0)
    visible = jnp.zeros((_SUBLANES, _LANES), jnp.int32)
    for r in range(rows):
        count = jnp.maximum(positions_ref[r] + 1, 0) // kpool_size
        visible = jnp.where(sublane == r, count, visible)
    ids = ids_ref[...]
    if rows < _SUBLANES:
        ids = jnp.concatenate(
            [ids, jnp.zeros((_SUBLANES - rows, width), jnp.int32)], axis=0
        )
    tiles = []
    for t in range(0, width, _LANES):
        tile = ids[:, t : t + _LANES]
        valid = (tile >= 0) & (tile < visible)
        tiles.append(jnp.where(valid, tile, kpool.PACKED_POOL_NONE))
    ids = jnp.concatenate(tiles, axis=1)
    grouped = jnp.concatenate(
        [ids[:, g * span : (g + 1) * span] for g in range(_GROUPS)], axis=0
    )
    # [vregs, 8, lanes]: id slot u's vreg on the leading axis, so a stride
    # below `vregs` is a min/max of two leading-axis slices.
    v = grouped.T.reshape(vregs, _SUBLANES, lanes)
    sub = jax.lax.broadcasted_iota(jnp.int32, (_SUBLANES, lanes), 0)
    group = jax.lax.broadcasted_iota(jnp.int32, (_SUBLANES, lanes), 1) // _SUBLANES

    def ascending(size: int):
        """Whether each index sorts up in merges of ``size`` (``size >= vregs``)."""
        if size >= width:
            return True
        if size < _SUBLANES * vregs:
            return (sub & (size // vregs)) == 0
        return (group & (size // (_SUBLANES * vregs))) == 0

    size = 2
    while size <= width:
        stride = size // 2
        while stride >= 1:
            if stride < vregs and size < vregs:
                # Leading axes [block, size bit, ..., stride bit, ...]: the
                # size bit of the vreg index picks the direction.
                x = v.reshape(
                    vregs // (2 * size),
                    2,
                    size // (2 * stride),
                    2,
                    stride,
                    _SUBLANES,
                    lanes,
                )
                a, b = x[:, :, :, 0], x[:, :, :, 1]
                low, high = jnp.minimum(a, b), jnp.maximum(a, b)
                a = jnp.concatenate([low[:, :1], high[:, 1:]], axis=1)
                b = jnp.concatenate([high[:, :1], low[:, 1:]], axis=1)
                v = jnp.stack([a, b], axis=3).reshape(vregs, _SUBLANES, lanes)
            elif stride < vregs:
                x = v.reshape(vregs // (2 * stride), 2, stride, _SUBLANES, lanes)
                a, b = x[:, 0], x[:, 1]
                low, high = jnp.minimum(a, b), jnp.maximum(a, b)
                up = ascending(size)
                if up is not True:
                    low, high = jnp.where(up, low, high), jnp.where(up, high, low)
                v = jnp.stack([low, high], axis=1).reshape(vregs, _SUBLANES, lanes)
            else:
                if stride < _SUBLANES * vregs:
                    shift, axis, extent = stride // vregs, 1, _SUBLANES
                    upper = (sub & shift) != 0
                else:
                    step = stride // (_SUBLANES * vregs)
                    shift, axis, extent = _SUBLANES * step, 2, lanes
                    upper = (group & step) != 0
                # roll(x, s)[i] == x[i - s]: the upper half of a pair reads its
                # partner below it, the lower half above it.
                partner = jnp.where(
                    upper,
                    pltpu.roll(v, shift, axis),
                    pltpu.roll(v, extent - shift, axis),
                )
                up = ascending(size)
                keep_low = ~upper if up is True else upper != up
                v = jnp.where(
                    keep_low, jnp.minimum(v, partner), jnp.maximum(v, partner)
                )
            stride //= 2
        size *= 2

    stage_ref[...] = v.reshape(span, lanes)
    # Index u = q + vregs * s sits at stage row 8 * q + s: read sublane s of
    # every vreg to get u in [vregs * s, vregs * (s + 1)).
    ordered = jnp.concatenate(
        [stage_ref[pl.ds(s, vregs, stride=_SUBLANES)] for s in range(_SUBLANES)],
        axis=0,
    )
    rows_out = ordered.T  # [lanes, span]
    out = jnp.concatenate(
        [rows_out[g * _SUBLANES : (g + 1) * _SUBLANES] for g in range(_GROUPS)], axis=1
    )
    out_ref[...] = out[:rows]


@functools.partial(jax.jit, static_argnames=("kpool_size", "interpret"))
def pack_pools(
    pool_ids: jax.Array,
    positions: jax.Array,
    *,
    kpool_size: int = kpool.INDEX_KPOOL,
    interpret: bool = False,
) -> jax.Array:
    """:func:`kpool.pack_pools` in one kernel; the output is identical.

    Args:
        pool_ids: ``[T, P]`` int32 pool ids in any order, -1 for none, with
            ``supports(T, P)``.
        positions: ``[T]`` int32 token positions.
    """
    rows, width = pool_ids.shape
    if not supports(rows, width) or positions.shape != (rows,):
        raise ValueError(f"unsupported shapes {pool_ids.shape}, {positions.shape}")
    return pl.pallas_call(
        functools.partial(_pack_pools_kernel, kpool_size=kpool_size),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec((rows, width), lambda i, _: (0, 0))],
            out_specs=pl.BlockSpec((rows, width), lambda i, _: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((width // _GROUPS, _SUBLANES * _GROUPS), jnp.int32)
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.int32),
        interpret=interpret,
    )(positions.astype(jnp.int32), pool_ids.astype(jnp.int32))
