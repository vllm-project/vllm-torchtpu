# SPDX-License-Identifier: Apache-2.0
"""Overlap independent SparseCore gathers and TensorCore CSA2 query chunks."""

import functools

import jax
import jax.numpy as jnp

from .cache import gather_csa2_kv_sc
from .csa2 import csa2

# Measured v7x TP1, 64 heads, page 64, bq 6: the DSpark K5 decode bucket of
# 48 x 6 queries takes 257 us in 96-row chunks against 285 us in one chunk,
# with bitwise-equal results. 144-, 72- and 48-row chunks were all slower
# than one chunk, so other small buckets keep a single chunk until measured.
# The 4096-query prefill bucket (bq 16) takes 1871 us as one gather and one
# attention against 2272 us in 128-row chunks (one request at a 21.7K-token
# prefix; 1665 vs 1981 us for three): the chunks' SparseCore gathers and
# TensorCore attention contend for HBM and pay per-call costs, which
# outweighs their overlap. One gather also returns the reusable KV directly.
_MEASURED_CHUNKS = {288: 96, 4096: 4096}


def csa2_gather_chunk_size(num_tokens: int) -> int:
    # On v7x TP1 with 64 heads, 128-row chunks overlap SC gather with TC
    # attention while retaining full gathered KV for subsequent layers.
    # Up to 512 queries, one gather and one attention is the default; see
    # `_MEASURED_CHUNKS` for the measured exceptions.
    if num_tokens in _MEASURED_CHUNKS:
        return _MEASURED_CHUNKS[num_tokens]
    if num_tokens > 512:
        return 128
    return num_tokens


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
    projection: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return attention and contiguous gathered KV for subsequent layer reuse.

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
    (``gather_csa2_kv_sc(deep=True)``). ``projection`` is csa2's, for a
    single chunk: the first result is then the projected attention.
    """
    if chunk_size < 1 or not q.shape[0]:
        raise ValueError("CSA2 pipeline requires nonempty queries and positive chunks")
    if projection is not None and q.shape[0] > chunk_size:
        raise ValueError("CSA2 pipeline projects only a single chunk")
    if records.shape != (q.shape[0], 512) or counts.shape != q.shape[:1]:
        raise ValueError("CSA2 pipeline requires [T,512] records and [T] counts")
    kwargs = dict(
        swa_metadata=metadata,
        swa_bounds=bounds,
        scale=scale,
        compress_ratio=compress_ratio,
        bq=bq,
    )
    if q.shape[0] <= chunk_size:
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
            projection=projection,
            **kwargs,
        )
        return output, gathered_words, gathered_scales

    scale_chunks = []
    # Every request row of both owners is written by exactly one chunk (KV
    # owner padding rows stay unspecified; no query tile reads them). The first
    # chunk allocates them as its own outputs: XLA merges identical
    # `lax.empty` buffers across layers, then copies one layer's owners so
    # the two in-place writers stay disjoint.
    owners = None
    previous = None
    current = gather_csa2_kv_sc(words, scales, records[:chunk_size], deep=deep_gather)
    for offset in range(0, q.shape[0], chunk_size):
        end = min(offset + chunk_size, q.shape[0])
        next_ids = records[end : end + chunk_size]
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
            gather_csa2_kv_sc(words, scales, next_ids, deep=deep_gather)
            if end < q.shape[0]
            else None
        )
        chunk_words, chunk_scales = current
        scale_chunks.append(chunk_scales)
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
            main_lengths=counts[offset:end],
            query_offset=offset,
            **destinations,
            **kwargs,
        )
        if following is not None:
            current = following
    assert previous is not None
    output, gathered_words = previous
    return output, gathered_words, jnp.concatenate(scale_chunks)
