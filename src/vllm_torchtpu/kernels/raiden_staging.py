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
"""Pack and unpack programs of Raiden block-major HBM staging.

`offload/raiden_staging.py` moves each KV block of a multi-shape cache
through one staging row; this module holds the row layout and the pure JAX
bodies that copy pages between the KV arrays and the rows. Their compiled
form is `layers/adapter/custom_ops/raiden_staging_op.py`. Both files are
under the runtime compile-cache key (`tpu_compiler._RUNTIME_CACHE_KEY_PATHS`
hashes `kernels/` and `layers/adapter/custom_ops/`), so an edit here
invalidates the compiled programs and an edit of the offload scheduling
logic does not.
"""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass

import jax

# A staging row is `(row_bytes // _LANES, _LANES)` int8. Rows are padded to a
# whole number of (32, 128) int8 tiles, so the row is exactly its physical
# bytes and dim 0 is the outermost physical dimension, as Raiden requires
# for block offsetting.
_LANES = 128
_ROW_ALIGN_BYTES = 32 * _LANES


def padded_row_bytes(payload_bytes: int) -> int:
    """A staging row holding `payload_bytes` of pages, tile-padded."""
    return -(-payload_bytes // _ROW_ALIGN_BYTES) * _ROW_ALIGN_BYTES


@dataclass(frozen=True)
class PoolGeometry:
    """One registered KV array: `num_blocks * split` rows of `shape[1:]`."""

    shape: tuple[int, ...]
    dtype: str
    itemsize: int

    def split(self, num_blocks: int) -> int:
        assert self.shape[0] % num_blocks == 0, (self.shape, num_blocks)
        return self.shape[0] // num_blocks

    def page_bytes(self, num_blocks: int) -> int:
        return self.split(num_blocks) * math.prod(self.shape[1:]) * self.itemsize


@dataclass(frozen=True)
class StagingLayout:
    """Where each array's page sits in a staging row."""

    num_blocks: int
    rows: int
    pools: tuple[PoolGeometry, ...]

    def __post_init__(self) -> None:
        if self.rows <= 0:
            raise ValueError(f"staging needs at least one row, got {self.rows}")
        if not self.pools:
            raise ValueError("staging needs at least one KV array")
        for pool in self.pools:
            if pool.shape[0] % self.num_blocks:
                raise ValueError(
                    f"KV array of shape {pool.shape} does not hold whole "
                    f"blocks of {self.num_blocks}"
                )

    @functools.cached_property
    def page_bytes(self) -> tuple[int, ...]:
        return tuple(pool.page_bytes(self.num_blocks) for pool in self.pools)

    @functools.cached_property
    def offsets(self) -> tuple[int, ...]:
        out, acc = [], 0
        for page in self.page_bytes:
            out.append(acc)
            acc += page
        return tuple(out)

    @property
    def payload_bytes(self) -> int:
        return sum(self.page_bytes)

    @property
    def row_bytes(self) -> int:
        """Bytes of one staging row: the pages plus tile padding."""
        return padded_row_bytes(self.payload_bytes)

    @property
    def staging_shape(self) -> tuple[int, int, int]:
        return (self.rows, self.row_bytes // _LANES, _LANES)

    def signature(self) -> str:
        """Short stable digest of the geometry (op names, logs)."""
        material = repr(
            (self.num_blocks, self.rows, [(p.shape, p.dtype) for p in self.pools])
        )
        return hashlib.sha256(material.encode()).hexdigest()[:12]


def _expand(blocks, split: int):
    """Block ids -> the `split` consecutive array rows of each block."""
    import jax.numpy as jnp

    if split == 1:
        return blocks
    offsets = jnp.arange(split, dtype=blocks.dtype)
    return (blocks[:, None] * split + offsets).reshape(-1)


def _to_bytes(x, n: int):
    """`(n * split, *page)` of any dtype -> `(n, page_bytes)` int8."""
    import jax.numpy as jnp

    # A 1-byte dtype bitcasts in place; a wider one gains a trailing dim of
    # its bytes (little-endian), which the reshape folds into the row.
    return jax.lax.bitcast_convert_type(x, jnp.int8).reshape(n, -1)


def _from_bytes(b, n: int, pool: PoolGeometry, split: int):
    """`(n, page_bytes)` int8 -> `(n * split, *page)` in the array's dtype."""
    import jax.numpy as jnp

    dtype = jnp.dtype(pool.dtype)
    shape = (n * split,) + tuple(pool.shape[1:])
    if pool.itemsize > 1:
        shape += (pool.itemsize,)
    return jax.lax.bitcast_convert_type(b.reshape(shape), dtype)


def make_pack_fn(layout: StagingLayout) -> Callable:
    """`(staging, pools, blocks, rows) -> staging'`: row `rows[i]` of the
    staging buffer gets every page of block `blocks[i]`, in layout order."""
    import jax.numpy as jnp

    def pack(staging, pools, blocks, rows):
        n = blocks.shape[0]
        parts = []
        for pool, geom in zip(pools, layout.pools):
            split = geom.split(layout.num_blocks)
            parts.append(_to_bytes(pool[_expand(blocks, split)], n))
        pad = layout.row_bytes - layout.payload_bytes
        if pad:
            parts.append(jnp.zeros((n, pad), jnp.int8))
        data = jnp.concatenate(parts, axis=1).reshape((n,) + layout.staging_shape[1:])
        return staging.at[rows].set(data)

    return pack


def make_unpack_fn(layout: StagingLayout) -> Callable:
    """`(pools, staging, rows, blocks) -> pools'`: block `blocks[i]` of every
    array gets its page back from staging row `rows[i]`."""

    def unpack(pools, staging, rows, blocks):
        n = rows.shape[0]
        data = staging[rows].reshape(n, layout.row_bytes)
        out = []
        for pool, geom, off, page in zip(
            pools, layout.pools, layout.offsets, layout.page_bytes
        ):
            split = geom.split(layout.num_blocks)
            vals = _from_bytes(data[:, off : off + page], n, geom, split)
            out.append(pool.at[_expand(blocks, split)].set(vals))
        return out

    return unpack
