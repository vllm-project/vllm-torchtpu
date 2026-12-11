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
"""Typed views of raw byte blocks inside Pallas TPU kernels.

A block ref holds bytes in the layout of its owning buffer (e.g. one
kernel block of the unified KV pool). Consumers that pack a different
element type into those bytes access them through a typed view: Mosaic
``ref.bitcast`` (which rescales the second-minor dim by the element-size
ratio) plus an optional narrowing reshape, both applied to the *ref*
before the load. Reshaping the ref keeps every access one whole vector
register; splitting lanes after the load costs a lane-crossing relayout
instead (measured on v7: 366 bundles / 448 vrot for the post-load split
against 87 / 0 for the ref-level reshape, on a 256 KiB pool block).
The pool gather/scatter kernels and the GDN V3 state seam share these
helpers so the bytes they exchange are identical.

The inverse, a view wider than the block's lanes (``lane_merge``), is not a
ref reshape: in the tiled VMEM layout consecutive rows are not contiguous.
Wide row ``r`` is block rows ``r * m .. r * m + m - 1`` side by side, so it
is read and written with strided sublane accesses, one per 128-lane group,
on a 128-lane view of the block (Mosaic's strided load/store needs a
128-lane memref).
"""

import jax
import jax.numpy as jnp

# Lane width of a vector register: the unit of a lane-merge access.
_LANES = 128


def _typed_view(block_ref, view_dtype, lane_split: int):
    """Raw block ref as a ``(rows, lanes // lane_split)`` view_dtype ref."""
    if jnp.dtype(block_ref.dtype) != jnp.dtype(view_dtype):
        block_ref = block_ref.bitcast(jnp.dtype(view_dtype))
    return block_ref.reshape(-1, block_ref.shape[-1] // lane_split)


def _merge_view(block_ref, view_dtype, lane_merge: int):
    """128-lane view of the block and the number of its rows per wide row."""
    # Strided sublane access is only validated for unpacked 32-bit rows.
    assert jnp.dtype(view_dtype).itemsize == 4, view_dtype
    lanes = block_ref.shape[-1]
    assert lanes % _LANES == 0, lanes
    ref = _typed_view(block_ref, view_dtype, lanes // _LANES)
    groups = lane_merge * lanes // _LANES
    assert ref.shape[0] % groups == 0, (ref.shape, groups)
    return ref, groups


def load_typed(
    block_ref, *, view_dtype, lane_split: int = 1, lane_merge: int = 1
) -> jax.Array:
    """Reads a raw block ref as ``(rows, lanes // lane_split)`` view_dtype,
    or as ``(rows // lane_merge, lanes * lane_merge)`` with ``lane_merge``."""
    if lane_merge == 1:
        return _typed_view(block_ref, view_dtype, lane_split)[...]
    assert lane_split == 1, (lane_split, lane_merge)
    ref, groups = _merge_view(block_ref, view_dtype, lane_merge)
    return jnp.concatenate([ref[j::groups, :] for j in range(groups)], axis=-1)


def store_typed(
    block_ref, values: jax.Array, *, lane_split: int = 1, lane_merge: int = 1
) -> None:
    """Inverse of ``load_typed``: stores ``values`` through a typed view of
    the raw block ref, which is fully written."""
    if lane_merge == 1:
        ref = _typed_view(block_ref, values.dtype, lane_split)
        ref[...] = values.reshape(ref.shape)
        return
    assert lane_split == 1, (lane_split, lane_merge)
    ref, groups = _merge_view(block_ref, values.dtype, lane_merge)
    for j in range(groups):
        ref[j::groups, :] = values[:, j * _LANES : (j + 1) * _LANES]
