# SPDX-License-Identifier: Apache-2.0
"""Overlap independent SparseCore gathers and TensorCore CSA2 query chunks."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import xla_metadata

from .cache import gather_csa2_kv_sc
from .csa2 import csa2

# Measured v7x TP1, 64 heads, page 64, bq 6: the DSpark K5 decode bucket of
# 48 x 6 queries takes 257 us in 96-row chunks against 285 us in one chunk,
# with bitwise-equal results. 144-, 72- and 48-row chunks were all slower
# than one chunk, so other small buckets keep a single chunk until measured.
_SMALL_CHUNKS = {288: 96}


def csa2_gather_chunk_size(num_tokens: int) -> int:
    # On v7x TP1 with 64 heads, 128-row chunks overlap SC gather with TC
    # attention while retaining full gathered KV for subsequent layers.
    # Up to 512 queries, one gather and one attention is the default; see
    # `_SMALL_CHUNKS` for the measured exceptions.
    if num_tokens > 512:
        return 128
    return _SMALL_CHUNKS.get(num_tokens, num_tokens)


class ChunkedAttention:
    """`csa2_pipeline`'s gather/attention interleave, fed record chunks in
    row order as they are produced.

    Chunk i's attention is issued with chunk i + 1's gather, once chunk i + 1
    is fed (or at `finish` for the last chunk), with the dependencies and
    owners `csa2_pipeline` describes. Alternatively a caller places each
    step: `prefetch` gathers a chunk at once and `attend` issues attention
    of gathered chunks.
    """

    def __init__(
        self,
        q: jax.Array,
        words: jax.Array | tuple[jax.Array, jax.Array],
        scales: jax.Array | tuple[jax.Array, jax.Array],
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
        deep_gather: bool,
    ):
        self.q, self.words, self.scales, self.swa = q, words, scales, swa
        self.starts, self.positions = starts, positions
        self.sink, self.rope = sink, rope
        self.chunk_size, self.deep_gather = chunk_size, deep_gather
        self.kwargs = dict(
            swa_metadata=metadata,
            swa_bounds=bounds,
            scale=scale,
            compress_ratio=compress_ratio,
            bq=bq,
        )
        self.records: list[jax.Array] = []
        self.counts: list[jax.Array] = []
        self.gathered: dict[int, tuple[jax.Array, jax.Array]] = {}
        self.scale_chunks: list[jax.Array] = []
        self.attended = 0
        self.previous = None

    def gather(
        self,
        ids: jax.Array,
        into: tuple[jax.Array, jax.Array] | None = None,
        row: int = 0,
    ) -> tuple[jax.Array, jax.Array]:
        """`gather_csa2_kv_sc` of this pipeline's KV."""
        return gather_csa2_kv_sc(
            self.words, self.scales, ids, deep=self.deep_gather, into=into, row=row
        )

    def feed(self, records: jax.Array, counts: jax.Array) -> None:
        """The next rows' [rows, 512] records and [rows] counts."""
        self._add(records, counts)
        if len(self.records) - 1 == self.attended:
            self.gathered[self.attended] = self.gather(records)
        while len(self.records) - self.attended > 1:
            self._attend()

    def prefetch(
        self,
        records: jax.Array,
        counts: jax.Array,
        gathered: tuple[jax.Array, jax.Array] | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """`feed` that gathers these rows now, or takes their ``gathered``
        words and scales; returns those. Their attention waits for `attend`
        or `finish`."""
        self._add(records, counts)
        if gathered is None:
            gathered = self.gather(records)
        self.gathered[len(self.records) - 1] = gathered
        return gathered

    def attend(
        self, chunks: int, after: tuple[jax.Array, ...] = (), group: int | None = None
    ) -> None:
        """Issue the next ``chunks`` gathered chunks' attention, after
        ``after``, in XLA scheduling group ``group`` when given."""
        for _ in range(chunks):
            self._attend(after, group)

    def _add(self, records: jax.Array, counts: jax.Array) -> None:
        rows = records.shape[0]
        if records.shape[1:] != (512,) or counts.shape != (rows,) or not rows:
            raise ValueError("CSA2 chunks are [rows, 512] records and [rows] counts")
        self.records.append(records)
        self.counts.append(counts)

    def finish(self) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Attention [T,H,512], gathered words [T,512,128] and scales [T,512]."""
        if sum(r.shape[0] for r in self.records) != self.q.shape[0]:
            raise ValueError("CSA2 chunks must cover every query row")
        while self.attended < len(self.records):
            self._attend()
        output, words = self.previous
        return output, words, jnp.concatenate(self.scale_chunks)

    def _attend(
        self, after: tuple[jax.Array, ...] = (), group: int | None = None
    ) -> None:
        chunk = self.attended
        offset = sum(r.shape[0] for r in self.records[:chunk])
        counts = self.counts[chunk]
        end = offset + counts.shape[0]
        current, q = self.gathered.pop(chunk), self.q
        following = chunk + 1
        ids = (
            (self.records[following],)
            if following < len(self.records) and following not in self.gathered
            else ()
        )
        if self.previous is not None and not ids:
            owners = self.previous
        elif self.previous is not None:
            # Consume every barrier result. Gating only the small index array
            # avoids carrying the multi-GiB source pools through the barrier.
            owners, current, ids = jax.lax.optimization_barrier(
                (self.previous, current, ids)
            )
        else:
            owners = None
            if ids:
                # Otherwise the scheduler can gather chunk 1 before chunk 0 and
                # wait for both before starting the first attention invocation.
                # Gating on q too keeps gather 1 beside attention 0: issued any
                # earlier, it competes with the Q projection for HBM bandwidth.
                current, ids, q = jax.lax.optimization_barrier((current, ids, q))
        if ids:
            self.gathered[following] = self.gather(ids[0])
        if after:
            current, _ = jax.lax.optimization_barrier((current, after))
        chunk_words, chunk_scales = current
        self.scale_chunks.append(chunk_scales)
        destinations = (
            dict(new_owners=True)
            if owners is None
            else dict(out=owners[0], kv_out=owners[1])
        )
        # Grouped calls inline into the caller's jit so the scheduling group
        # reaches the Pallas call instead of the inner jit boundary.
        attend = csa2 if group is None else csa2.__wrapped__
        self.previous = attend(
            q,
            chunk_words,
            chunk_scales,
            self.swa,
            jnp.clip(self.starts - offset, 0, end - offset),
            self.positions[offset:end],
            self.sink,
            self.rope[offset:end],
            main_lengths=counts,
            query_offset=offset,
            **destinations,
            **self.kwargs,
        )
        if group is not None:
            self.previous = jax.tree.map(
                lambda x: xla_metadata.set_xla_metadata(x, _scheduling_group_id=group),
                self.previous,
            )
        self.attended += 1


@functools.partial(
    jax.jit,
    static_argnames=(
        "chunk_size",
        "bq",
        "scale",
        "compress_ratio",
        "deep_gather",
        "stage_width",
        "vmem_output",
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
    stage: jax.Array | None = None,
    stage_offset: jax.Array | None = None,
    stage_width: int = 0,
    vmem_output: bool = False,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array, jax.Array]:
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
    (``gather_csa2_kv_sc(deep=True)``).

    ``stage``, ``stage_offset`` and ``stage_width`` (``csa2``'s) need a single
    chunk; the attention is then ``(output, staged)``.
    """
    if chunk_size < 1 or not q.shape[0]:
        raise ValueError("CSA2 pipeline requires nonempty queries and positive chunks")
    if records.shape != (q.shape[0], 512) or counts.shape != q.shape[:1]:
        raise ValueError("CSA2 pipeline requires [T,512] records and [T] counts")
    if q.shape[0] <= chunk_size:
        # Rows from starts[B] are padding that csa2 never attends.
        gathered_words, gathered_scales = gather_csa2_kv_sc(
            words, scales, records, deep=deep_gather, starts=starts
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
            swa_metadata=metadata,
            swa_bounds=bounds,
            scale=scale,
            compress_ratio=compress_ratio,
            bq=bq,
            stream_metadata=True,
            stage=stage,
            stage_offset=stage_offset,
            stage_width=stage_width,
            vmem_output=vmem_output,
        )
        return output, gathered_words, gathered_scales
    if stage is not None or vmem_output:
        raise ValueError("CSA2 stage and vmem_output need a single attention chunk")
    pipeline = ChunkedAttention(
        q,
        words,
        scales,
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
    for offset in range(0, q.shape[0], chunk_size):
        pipeline.feed(
            records[offset : offset + chunk_size], counts[offset : offset + chunk_size]
        )
    return pipeline.finish()
