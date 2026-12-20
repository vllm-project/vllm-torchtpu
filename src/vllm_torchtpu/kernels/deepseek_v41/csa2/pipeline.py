# SPDX-License-Identifier: Apache-2.0
"""Overlap independent SparseCore gathers and TensorCore CSA2 query chunks."""

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from .cache import gather_csa2_kv_sc
from .csa2 import csa2

# DSv4.1 v7x TP1: pipeline the 48 x 6 verify bucket in three chunks.
# For the 2K bucket, one gather returns the reusable KV directly.
_GATHER_CHUNKS = {288: 96, 2048: 2048}


def csa2_gather_chunk_size(num_tokens: int) -> int:
    """Select a static chunk size from the adapter's compiled query shape."""
    return _GATHER_CHUNKS.get(num_tokens, num_tokens if num_tokens <= 512 else 128)


@functools.partial(
    jax.jit,
    static_argnames=(
        "chunk_size",
        "bq",
        "scale",
        "compress_ratio",
        "deep_gather",
    ),
)
def csa2_pipeline(
    q: jax.Array,
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    swa: jax.Array | tuple[jax.Array, jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array | None,
    counts: jax.Array,
    *,
    chunk_size: int,
    bq: int,
    scale: float,
    compress_ratio: int,
    deep_gather: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return attention and contiguous gathered KV for subsequent layer reuse.

    ``records`` are physical [T,512] IDs with ``counts`` valid per row; see
    `csa2_pipeline_chunks` for the schedule.
    """
    if records.shape != (q.shape[0], 512) or counts.shape != q.shape[:1]:
        raise ValueError("CSA2 pipeline requires [T,512] records and [T] counts")
    output, gathered_words, gathered_scales, _ = csa2_pipeline_chunks(
        q,
        words,
        scales,
        lambda start, end: (records[start:end], counts[start:end]),
        swa,
        starts,
        positions,
        sink,
        rope,
        metadata,
        bounds,
        chunk_size=chunk_size,
        bq=bq,
        scale=scale,
        compress_ratio=compress_ratio,
        deep_gather=deep_gather,
    )
    return output, gathered_words, gathered_scales


def csa2_attend_rows(
    q: jax.Array,
    gathered: tuple[jax.Array, jax.Array],
    counts: jax.Array,
    owners: tuple[jax.Array, jax.Array] | None,
    swa: jax.Array | tuple[jax.Array, jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope: jax.Array,
    *,
    offset: int,
    kv_owner: bool = False,
    **kwargs: Any,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Attention of query rows from ``offset``, written into whole-T owners.

    ``gathered`` holds the rows' KV words and scales. Without ``owners`` the
    call allocates them; only these rows are written. Returns the owners
    (attention output, gathered KV words) for the next row range. With
    ``kv_owner``, ``gathered`` is already the whole-T KV owner pair holding
    these rows, and ``owners`` and the result are the attention output alone.
    """
    end = offset + counts.shape[0]
    if owners is None:
        destinations = dict(new_owners=True)
    elif kv_owner:
        destinations = dict(out=owners)
    else:
        destinations = dict(out=owners[0], kv_out=owners[1])
    return csa2(
        q,
        *gathered,
        swa,
        jnp.clip(starts - offset, 0, end - offset),
        positions[offset:end],
        sink,
        rope[offset:end],
        main_lengths=counts,
        query_offset=offset,
        kv_owner=kv_owner,
        **destinations,
        **kwargs,
    )


def csa2_pipeline_chunks(
    q: jax.Array,
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    chunk_records: Callable[[int, int], tuple[jax.Array, jax.Array]],
    swa: jax.Array | tuple[jax.Array, jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array | None,
    *,
    chunk_size: int,
    bq: int,
    scale: float,
    compress_ratio: int,
    deep_gather: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Attention, gathered KV and counts, resolving each chunk's records lazily.

    ``chunk_records(start, end)`` returns physical [end - start, 512] IDs and
    their valid counts. Records for chunk i+1 are resolved on the TensorCore
    while the SparseCore gathers chunk i, so a page lookup costs no time in
    this SparseCore-bound loop.

    Gather i+1 and attention i have independent inputs. A dependency through
    attention i-1 bounds the prefetch distance without placing either operation
    behind the other. Gather into independent arrays; a shared destination
    would serialize its writer with the preceding chunk's attention reader.
    Each attention chunk writes its output rows and copies its staged KV rows
    in place into two whole-T owners, so later layers reuse contiguous KV with
    one persistent attention launch, without a per-chunk output update or a
    KV-word concatenation after the pipeline. Only the small FP32 scale
    chunks are still joined. Output padding rows (past the last request) are
    zero in the attention owner and unspecified in the KV owner.
    Only query boundaries become chunk-relative; SWA metadata and noncausal
    bounds retain their absolute positions, including future draft tokens.

    ``deep_gather`` selects the three-slot SparseCore gather
    (``gather_csa2_kv_sc(deep=True)``).
    """
    if chunk_size < 1 or not q.shape[0]:
        raise ValueError("CSA2 pipeline requires nonempty queries and positive chunks")
    kwargs = dict(
        swa_metadata=metadata,
        swa_bounds=bounds,
        scale=scale,
        compress_ratio=compress_ratio,
        bq=bq,
    )
    if q.shape[0] <= chunk_size:
        records, counts = chunk_records(0, q.shape[0])
        gathered_words, gathered_scales = gather_csa2_kv_sc(
            words, scales, records, deep=deep_gather
        )
        output = csa2(
            q,
            gathered_words,
            gathered_scales,
            swa,
            starts,
            positions,
            sink,
            rope,
            main_lengths=counts,
            stream_metadata=True,
            **kwargs,
        )
        return output, gathered_words, gathered_scales, counts

    scale_chunks, count_chunks = [], []
    # Every request row of both owners is written by exactly one chunk (KV
    # owner padding rows stay unspecified; no query tile reads them). The first
    # chunk allocates them as its own outputs: XLA merges identical
    # `lax.empty` buffers across layers, then copies one layer's owners so
    # the two in-place writers stay disjoint.
    owners = None
    previous = None
    records, counts = chunk_records(0, chunk_size)
    current = gather_csa2_kv_sc(words, scales, records, deep=deep_gather)
    for offset in range(0, q.shape[0], chunk_size):
        end = min(offset + chunk_size, q.shape[0])
        following_end = min(end + chunk_size, q.shape[0])
        next_ids = chunk_records(end, following_end) if end < q.shape[0] else None
        if previous is not None:
            # Consume every barrier result. Gating only the small index array
            # avoids carrying the multi-GiB source pools through the barrier.
            owners, current, next_ids = jax.lax.optimization_barrier(
                (previous, current, next_ids)
            )
        elif end < q.shape[0]:
            # Otherwise the scheduler can gather chunk 1 before chunk 0 and
            # wait for both before starting the first attention invocation.
            # Gating on q too keeps gather 1 beside attention 0: issued any
            # earlier, it competes with the Q projection for HBM bandwidth.
            current, next_ids, q = jax.lax.optimization_barrier((current, next_ids, q))
        following = (
            gather_csa2_kv_sc(words, scales, next_ids[0], deep=deep_gather)
            if next_ids is not None
            else None
        )
        chunk_words, chunk_scales = current
        scale_chunks.append(chunk_scales)
        count_chunks.append(counts)
        destinations = (
            dict(new_owners=True)
            if owners is None
            else dict(out=owners[0], kv_out=owners[1])
        )
        previous = csa2(
            q,
            chunk_words,
            chunk_scales,
            swa,
            jnp.clip(starts - offset, 0, end - offset),
            positions[offset:end],
            sink,
            rope[offset:end],
            main_lengths=counts,
            query_offset=offset,
            **destinations,
            **kwargs,
        )
        if following is not None:
            current = following
            counts = next_ids[1]
    assert previous is not None
    output, gathered_words = previous
    return (
        output,
        gathered_words,
        jnp.concatenate(scale_chunks),
        jnp.concatenate(count_chunks),
    )
