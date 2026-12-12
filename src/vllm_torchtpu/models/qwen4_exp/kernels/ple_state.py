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
"""Pure JAX kernels for packing per-request PLE state in a KV pool."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Sequence

# TPU HBM flushes subnormal bf16 and canonicalizes fp8 NaN bit patterns, so
# raw values are split into planar 4-bit nibbles (0..15) rather than bit-cast
# directly.
_NIBBLE_BITS = 4
_MATRIX_NDIM = 2
_WINDOW_NDIM = 3
_POOL_NDIM = 5


def pages_per_block(
    *,
    pool_shape: Sequence[int],
    block_size: int,
    is_lbhnc: bool = False,
) -> int:
    """Kernel pages per scheduler block of a per-region 5-D attention pool."""
    if len(pool_shape) != _POOL_NDIM:
        raise NotImplementedError(
            f"Qwen4Exp PLE state needs a per-region 5-D pool, got {pool_shape}."
        )
    page_tokens = pool_shape[-1] if is_lbhnc else pool_shape[1]
    if block_size % page_tokens:
        raise ValueError(
            f"Block size {block_size} is not a multiple of the pool's "
            f"{page_tokens}-token pages."
        )
    return block_size // page_tokens


def read_states(
    *,
    pool: jax.Array,
    block_ids: jax.Array,
    pages_per_block: int,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Each request's (conv_window, ngram_context), bit-exact as last written."""
    window_dtype = jnp.dtype(window_dtype)
    w_elems, state_elems = _state_elems(
        pool.dtype, window_shape, window_dtype, context_len
    )
    pages_needed = _state_pages(pool, pages_per_block, state_elems)
    offsets = jnp.arange(pages_needed, dtype=block_ids.dtype)
    page_ids = (block_ids[:, None] * pages_per_block + offsets[None, :]).reshape(-1)
    # Gather axis 0 directly before reshaping so XLA does not relayout the full pool.
    flat = pool[page_ids].reshape(block_ids.shape[0], -1)
    if _store_window_directly(pool.dtype, window_dtype):
        window = flat[:, :w_elems].reshape(block_ids.shape[0], *window_shape)
    else:
        window = _decode_nibbles(flat[:, :w_elems], window_dtype, window_shape)
    context = _decode_nibbles(flat[:, w_elems:state_elems], jnp.int32, (context_len,))
    return window, context


def write_states(
    *,
    pool: jax.Array,
    block_ids: jax.Array,
    ends: jax.Array,
    conv_input: jax.Array,
    prev_windows: jax.Array,
    token_ids: jax.Array,
    prev_context: jax.Array,
    query_start_loc: jax.Array,
    pages_per_block: int,
) -> jax.Array:
    """Returns ``pool`` with valid PLE checkpoint entries updated without padding.

    ``block_ids`` and ``ends`` have shape ``[slots, num_reqs]`` where column
    ``r`` belongs to request ``r``. Entries outside ``(0, num_blocks)`` (such as
    null block 0) are skipped without materializing a ``[slots * num_reqs, ...]``
    window or encoded-state buffer. Remaining entries are written in row-major
    ``(slot, req)`` order so later slots win on duplicate block IDs. In-place
    buffer reuse happens through pool donation in ``adapter/ple_state.py``.
    """
    if block_ids.ndim != _MATRIX_NDIM or ends.shape != block_ids.shape:
        raise ValueError(
            f"block_ids and ends must both be 2-D [slots, num_reqs], got "
            f"{block_ids.shape} and {ends.shape}."
        )
    slots, num_reqs = block_ids.shape
    if prev_windows.ndim != _WINDOW_NDIM or prev_windows.shape[0] != num_reqs:
        raise ValueError(
            f"prev_windows must be [{num_reqs}, rows, channels], got "
            f"{prev_windows.shape}."
        )
    if (
        prev_context.ndim != _MATRIX_NDIM
        or prev_context.shape[0] != num_reqs
        or prev_context.dtype != jnp.int32
    ):
        raise ValueError(
            f"prev_context must be int32 [{num_reqs}, n], got "
            f"{prev_context.dtype} {prev_context.shape}."
        )
    if (
        conv_input.ndim != _MATRIX_NDIM
        or conv_input.shape[0] == 0
        or conv_input.shape[1] != prev_windows.shape[2]
    ):
        raise ValueError(
            f"conv_input must be [num_tokens > 0, {prev_windows.shape[2]}], "
            f"got {conv_input.shape}."
        )
    if (
        token_ids.ndim != 1
        or token_ids.shape[0] != conv_input.shape[0]
        or token_ids.dtype != jnp.int32
    ):
        raise ValueError(
            f"token_ids must be int32 [{conv_input.shape[0]}], got "
            f"{token_ids.dtype} {token_ids.shape}."
        )
    if query_start_loc.shape != (num_reqs + 1,):
        raise ValueError(
            f"query_start_loc must be [{num_reqs + 1}], got {query_start_loc.shape}."
        )

    window_shape = (prev_windows.shape[1], prev_windows.shape[2])
    context_len = prev_context.shape[1]
    _, state_elems = _state_elems(
        pool.dtype, window_shape, prev_windows.dtype, context_len
    )
    pages_needed = _state_pages(pool, pages_per_block, state_elems)
    padded_elems = pages_needed * math.prod(pool.shape[1:])
    page_out_shape = (pages_needed, *pool.shape[1:])
    num_blocks = pool.shape[0] // pages_per_block
    store_directly = _store_window_directly(pool.dtype, prev_windows.dtype)

    total_entries = slots * num_reqs
    flat_blocks = block_ids.reshape(total_entries)
    flat_ends = ends.reshape(total_entries)
    # Bound upper range too because dynamic_update_slice clamps out-of-range starts.
    valid = (flat_blocks > 0) & (flat_blocks < num_blocks)
    order = jnp.argsort(~valid, stable=True)
    num_valid = jnp.sum(valid, dtype=jnp.int32)
    trailing_zeros = (0,) * (pool.ndim - 1)

    def _update_valid(step: jax.Array, carry: jax.Array) -> jax.Array:
        idx = order[step]
        block_id = flat_blocks[idx]
        req = idx % num_reqs
        end = flat_ends[idx]
        start = query_start_loc[req]
        win_row = _tail_row(conv_input, prev_windows[req], start, end)
        ctx_row = _tail_row(token_ids, prev_context[req], start, end)
        if store_directly:
            win_encoded = win_row.reshape(-1)
        else:
            win_encoded = _encode_nibbles_row(win_row, pool.dtype)
        ctx_encoded = _encode_nibbles_row(ctx_row, pool.dtype)
        data = jnp.concatenate([win_encoded, ctx_encoded], axis=0)
        data = jnp.pad(data, (0, padded_elems - data.shape[0]))
        block_pages = data.reshape(page_out_shape)
        start_indices = (block_id * pages_per_block, *trailing_zeros)
        return jax.lax.dynamic_update_slice(carry, block_pages, start_indices)

    return jax.lax.fori_loop(0, num_valid, _update_valid, pool)


def _tail_row(
    rows: jax.Array,
    history_row: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """Last len(history_row) rows of history_row followed by rows[start:start+end]."""
    length = history_row.shape[0]
    num_tokens = rows.shape[0]
    span = min(length, num_tokens)
    # Slice one contiguous [span, ...] tile so XLA keeps conv_input out of loop copies.
    lo = jnp.clip(start + end - span, 0, num_tokens - span)
    chunk = jax.lax.dynamic_slice_in_dim(rows, lo, span, axis=0)
    source = end - length + jnp.arange(length, dtype=jnp.int32)
    chunk_idx = jnp.clip(start + source - lo, 0, max(span - 1, 0))
    hist_idx = jnp.clip(length + source, 0, length - 1)
    from_step = chunk[chunk_idx].astype(history_row.dtype)
    from_history = history_row[hist_idx]
    valid = (source >= 0).reshape((length,) + (1,) * (history_row.ndim - 1))
    return jnp.where(valid, from_step, from_history)


def _store_window_directly(
    pool_dtype: jax.typing.DTypeLike, window_dtype: jax.typing.DTypeLike
) -> bool:
    """Store window natively when pool matches window_dtype and is not fp8."""
    resolved_pool = jnp.dtype(pool_dtype)
    return resolved_pool == jnp.dtype(window_dtype) and resolved_pool != jnp.dtype(
        jnp.float8_e4m3fn
    )


def _state_pages(pool: jax.Array, pages_per_block: int, state_elems: int) -> int:
    """Leading pages per block required to store ``state_elems``."""
    page_elems = math.prod(pool.shape[1:])
    block_elems = pages_per_block * page_elems
    if state_elems > block_elems:
        raise ValueError(
            f"PLE state needs {state_elems} elements but a state block has "
            f"{block_elems}."
        )
    return math.ceil(state_elems / page_elems)


def _uint_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
    return jnp.dtype(f"uint{jax.dtypes.itemsize_bits(dtype)}")


def _nibbles_per_elem(dtype: jax.typing.DTypeLike) -> int:
    return jax.dtypes.itemsize_bits(dtype) // _NIBBLE_BITS


def _encode_nibbles_row(values: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
    """Split one state row into planar 4-bit nibbles (0..15), exact in fp8 and bf16.

    Stacking nibble planes along axis 0 keeps the trailing channel dimension
    lane-aligned on TPU and flattens to the exact planar layout decoded by
    ``_decode_nibbles``.
    """
    bits = jax.lax.bitcast_convert_type(values, _uint_dtype(values.dtype))
    planes = jnp.stack(
        [
            ((bits >> (_NIBBLE_BITS * k)) & 0xF).astype(dtype)
            for k in range(_nibbles_per_elem(values.dtype))
        ],
        axis=0,
    )
    return planes.reshape(-1)


def _decode_nibbles(
    encoded: jax.Array, dtype: jax.typing.DTypeLike, item_shape: tuple[int, ...]
) -> jax.Array:
    uint_dtype = _uint_dtype(dtype)
    parts = jnp.split(encoded, _nibbles_per_elem(dtype), axis=-1)
    acc = jnp.zeros(parts[0].shape, dtype=uint_dtype)
    for k, part in enumerate(parts):
        nibble = jnp.round(part.astype(jnp.float32)).astype(uint_dtype)
        acc = acc | (nibble << (_NIBBLE_BITS * k))
    return jax.lax.bitcast_convert_type(
        acc.reshape(encoded.shape[0], *item_shape), dtype
    )


def _state_elems(
    pool_dtype: jax.typing.DTypeLike,
    window_shape: tuple[int, int],
    window_dtype: jax.typing.DTypeLike,
    context_len: int,
) -> tuple[int, int]:
    window_count = math.prod(window_shape)
    context_elems = context_len * _nibbles_per_elem(jnp.int32)
    if _store_window_directly(pool_dtype, window_dtype):
        window_elems = window_count
    else:
        window_elems = window_count * _nibbles_per_elem(window_dtype)
    return window_elems, window_elems + context_elems
