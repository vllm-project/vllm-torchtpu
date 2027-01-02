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
"""A large all-reduce in row chunks, each chunk's row-wise consumer beside the
next chunk's reduction.

XLA runs an all-reduce of at least
``--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes`` on the
SparseCore, asynchronously to the TensorCore, but a consumer of the whole
result waits for all of it. :func:`all_reduce_rows_then` reduces the rows in
chunks and runs the consumer of chunk k on the TensorCore while chunk k + 1
reduces, so only the first chunk's reduction and the last chunk's consumer
stay exposed.

XLA would merge independent chunk all-reduces into one, and its scheduler
would wait for every chunk before the first consumer, so the chunks are
chained: chunk k + 1's operand passes an optimization barrier with chunk k's
result and chunk k - 1's consumer outputs. That leaves one order: chunk
k + 1's reduction starts once chunk k - 1's consumer is done, and runs beside
chunk k's consumer.

A chunk under the threshold would run on the TensorCore, so the chunk count
follows the flag (:func:`row_chunks`): with tpu7x's default (64 MiB, from
``env_override``) an [8192, 4096] bf16 all-reduce stays whole; at 16 MiB it
splits in 4.

With ``TPU_FP8_WIRE_ROW_CHUNKED_ALL_REDUCE`` each chunk is cast to FP8 E5M2
and reduced as such, one byte per element on the wire, so the chunk count is
sized on that. E5M2 keeps bf16's exponent range down to 2**-16 (subnormal)
and up to 57344, so the rows need no scale, and the cast fuses into the
chunk's producer and consumer; the sums round to 2 mantissa bits.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.env_override import libtpu_flag_value

SC_ALL_REDUCE_OFFLOAD_FLAG = (
    "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes"
)

# More chunks hide more of the reduction but pay a fixed cost per chunk in
# both the all-reduce and its consumer.
MAX_ROW_CHUNKS = 8

# Rows per chunk stay a multiple of the mHC seam kernel's largest token block
# (fused_post_pre_kernel.fused_post_pre_gated), whose smaller blocks divide it,
# so the seam of a chunk fills whole blocks of the step's layer input.
_ROW_ALIGN = 256


def sc_all_reduce_offload_min_bytes() -> int | None:
    """The SparseCore all-reduce offload threshold libtpu reads from
    ``LIBTPU_INIT_ARGS`` (the user's, or ``env_override``'s default), or
    None."""
    value = libtpu_flag_value(SC_ALL_REDUCE_OFFLOAD_FLAG)
    return int(value) if value else None


def fp8_wire() -> bool:
    """Whether :func:`all_reduce_rows_then` reduces its chunks as E5M2."""
    return envs.TPU_FP8_WIRE_ROW_CHUNKED_ALL_REDUCE


def row_chunks(rows: Any, row_bytes: int) -> int:
    """How many row chunks an all-reduce of `rows` bf16 rows of `row_bytes`
    is reduced in: the most, up to MAX_ROW_CHUNKS, that split the rows evenly
    and each stay at the SparseCore offload threshold on the wire (half the
    bytes with :func:`fp8_wire`); 1 for none.

    `rows` may be a traced token count: each comparison is then a guard on
    it, which the backbone warmup traces each side of
    (compilation/shape_variants.py)."""
    threshold = sc_all_reduce_offload_min_bytes()
    if not threshold:
        return 1
    if fp8_wire():
        row_bytes //= 2
    n = MAX_ROW_CHUNKS
    while n > 1:
        if rows * row_bytes >= n * threshold and rows % (n * _ROW_ALIGN) == 0:
            return n
        n //= 2
    return 1


def project_in_row_chunks(
    project: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, chunks: int
) -> torch.Tensor:
    """`project(x)` for a row-wise `project`, computed per row chunk when
    `chunks` > 1: a row-chunked all-reduce of the result then reduces each
    chunk as it is produced, with no copy to split it off."""
    if chunks == 1:
        return project(x)
    return torch.cat([project(c) for c in x.chunk(chunks)], dim=0)


def project_rows_into_one_buffer(
    project: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    chunks: int,
    new_rows: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """`project(x)` for a row-wise `project` of an `x` that arrives in row
    chunks (a row-chunked reduce seam's layer input): each of `chunks` row
    chunks is projected and written into one output buffer in place, so its
    projection can start once its rows are final. Unlike concatenating the
    pieces (`project_in_row_chunks`), the writes fuse into the projections
    and leave no copy of the whole output after them.

    `new_rows(first, chunks)`, for `chunks` equal chunks, allocates the
    buffer from the first chunk's projection instead of `first.new_empty`.
    Every row is written before it is returned, so it may be uninitialized
    (`uninitialized_rows`)."""
    if chunks == 1:
        return project(x)
    parts = x.chunk(chunks)
    first = project(parts[0])
    if new_rows is None:
        out = first.new_empty((x.shape[0], *first.shape[1:]))
    else:
        if len(parts) != chunks or parts[-1].shape[0] != parts[0].shape[0]:
            raise ValueError(f"{x.shape[0]} rows do not split in {chunks} equal chunks")
        out = new_rows(first, chunks)
    out[: parts[0].shape[0]] = first
    start = parts[0].shape[0]
    for part in parts[1:]:
        out[start : start + part.shape[0]] = project(part)
        start += part.shape[0]
    return out


def all_reduce_rows_then(
    partial: jax.Array,
    axis_name: Any,
    consumer: Callable[..., tuple[tuple[jax.Array, ...], Any]],
    *rows: jax.Array,
    carry: Any = None,
    parts_first: bool = False,
) -> tuple[tuple[jax.Array, ...], Any]:
    """A row-wise `consumer` of `psum(partial, axis_name)`, with `partial`
    reduced in :func:`row_chunks` chunks and each chunk's consumer beside the
    next chunk's reduction. Inside a shard_map over `axis_name`.

    With `parts_first`, every later chunk of `partial` is final before the
    next chunk's reduction starts, so producing them (a projection per chunk,
    say) fills the wait on the first chunk's reduction instead of running
    after its consumer.

    `consumer(chunk, chunks, reduced, *rows, carry)` takes chunk `chunk` of
    `chunks` (the reduced rows and the same rows of each of `rows`) and
    returns its token-major outputs and the next `carry` (a buffer the chunks
    fill in place, say). Returns the outputs concatenated over the chunks and
    the last carry.

    With :func:`fp8_wire`, each chunk goes on the wire as E5M2: every value,
    and every partial sum the reduction forms, must stay below 57344 in
    magnitude, or it becomes infinite. `reduced` then comes as E5M2, for a
    consumer to read without a cast of its own (the mHC seam kernel), or to
    upcast.
    """
    n = row_chunks(
        partial.shape[0], partial.size // partial.shape[0] * partial.dtype.itemsize
    )
    if n == 1:
        return consumer(0, 1, jax.lax.psum(partial, axis_name), *rows, carry)
    parts = jnp.split(partial, n)
    chunk_rows = list(zip(*(jnp.split(r, n) for r in rows)))
    if fp8_wire():
        parts = [p.astype(jnp.float8_e5m2) for p in parts]
    reduced = jax.lax.psum(parts[0], axis_name)
    outs: list[tuple[jax.Array, ...]] = []
    for k in range(n):
        if k + 1 < n:
            after = (reduced, *(outs[-1] if outs else ()), carry)
            if parts_first:
                after += tuple(parts[k + 2 :])
            operand, _ = jax.lax.optimization_barrier((parts[k + 1], after))
            next_reduced = jax.lax.psum(operand, axis_name)
        out, carry = consumer(k, n, reduced, *chunk_rows[k], carry)
        outs.append(out)
        if k + 1 < n:
            reduced = next_reduced
    return tuple(jnp.concatenate(chunks, axis=0) for chunks in zip(*outs)), carry
