# SPDX-License-Identifier: Apache-2.0
"""lower_glm_dcp_row_spans with its per-geometry span cache returns exactly the
spans of the uncached loop, for request lengths in any order (the cache grows,
is sliced and reused across lengths and geometries)."""

import dataclasses
import itertools

import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import byte_spans as bs


def _reference(
    *,
    num_tokens,
    page_tokens,
    live_bytes_per_block,
    row_bytes,
    dst_dcp_size,
    interleave_tokens,
    lanes=1,
):
    chunk_bytes = bs.glm_dcp_chunk_bytes(
        page_tokens=page_tokens,
        live_bytes_per_block=live_bytes_per_block,
        row_bytes=row_bytes,
        interleave_tokens=interleave_tokens,
    )
    chunks_per_page = page_tokens // interleave_tokens
    last_chunk = (num_tokens - 1) // interleave_tokens
    chunks_per_rank = last_chunk // dst_dcp_size + 1
    spans = []
    for chunk in range(chunks_per_rank * dst_dcp_size):
        src_page, src_chunk = divmod(min(chunk, last_chunk), chunks_per_page)
        spans.append(
            bs.PoolByteSpan(
                src_block_ordinal=src_page,
                src_offset_bytes=src_chunk * chunk_bytes,
                dst_block_index=0,
                dst_offset_bytes=chunk // dst_dcp_size * chunk_bytes,
                size_bytes=chunk_bytes,
                dst_unit_ordinal=chunk % dst_dcp_size if dst_dcp_size > 1 else None,
            )
        )
    if lanes > 1:
        # One copy per DCP lane, to unit lane * dst_dcp_size + chunk % dst_dcp_size.
        spans = [
            dataclasses.replace(
                span, dst_unit_ordinal=lane * dst_dcp_size + chunk % dst_dcp_size
            )
            for chunk, span in enumerate(spans)
            for lane in range(lanes)
        ]
    return tuple(spans), len(spans) * chunk_bytes


@pytest.mark.parametrize(
    "dst_dcp_size,interleave_tokens", [(8, 256), (8, 64), (1, 256), (16, 128), (4, 1)]
)
def test_row_span_cache_matches_reference(dst_dcp_size, interleave_tokens):
    page_tokens, live, row = 256, 256 * 656, 656
    lengths = [
        147200,
        1,
        255,
        256,
        257,
        4096,
        1048576,
        512 * 3 + 7,
        109568,
        300000,
        2,
        147200,
    ]
    for num_tokens in itertools.chain(lengths, reversed(lengths)):
        num_pages = (num_tokens + page_tokens - 1) // page_tokens
        block_ids = tuple(range(1000, 1000 + num_pages))
        got = bs.lower_glm_dcp_row_spans(
            tag="mla.nope.s0",
            num_tokens=num_tokens,
            page_tokens=page_tokens,
            live_bytes_per_block=live,
            row_bytes=row,
            block_ids=block_ids,
            dst_dcp_size=dst_dcp_size,
            interleave_tokens=interleave_tokens,
        )
        want_spans, want_bytes = _reference(
            num_tokens=num_tokens,
            page_tokens=page_tokens,
            live_bytes_per_block=live,
            row_bytes=row,
            dst_dcp_size=dst_dcp_size,
            interleave_tokens=interleave_tokens,
        )
        assert got.spans == want_spans
        assert got.declared_bytes == want_bytes
        assert got.block_ids == block_ids and got.dst_space_version == 1


@pytest.mark.parametrize(
    "dst_dcp_size,lanes,interleave_tokens",
    [(8, 2, 256), (8, 2, 4), (4, 4, 64), (1, 2, 256)],
)
def test_row_span_cache_matches_reference_per_lane(
    dst_dcp_size, lanes, interleave_tokens
):
    # TP > DCP (dst_shards = lanes * dst_dcp_size): the cached per-lane spans are
    # byte-identical to building one copy per lane from the uncached spans, and
    # the one-lane spans of the same geometry (a separate cache entry) stay so.
    page_tokens, live, row = 256, 256 * 656, 656
    lengths = [147200, 1, 255, 256, 257, 4096, 512 * 3 + 7, 109568, 2, 147200]
    for num_tokens in itertools.chain(lengths, reversed(lengths)):
        num_pages = (num_tokens + page_tokens - 1) // page_tokens
        block_ids = tuple(range(1000, 1000 + num_pages))
        for n_lanes in (lanes, 1):
            got = bs.lower_glm_dcp_row_spans(
                tag="mla.nope.s0",
                num_tokens=num_tokens,
                page_tokens=page_tokens,
                live_bytes_per_block=live,
                row_bytes=row,
                block_ids=block_ids,
                dst_dcp_size=dst_dcp_size,
                interleave_tokens=interleave_tokens,
                dst_shards=n_lanes * dst_dcp_size,
            )
            want_spans, want_bytes = _reference(
                num_tokens=num_tokens,
                page_tokens=page_tokens,
                live_bytes_per_block=live,
                row_bytes=row,
                dst_dcp_size=dst_dcp_size,
                interleave_tokens=interleave_tokens,
                lanes=n_lanes,
            )
            assert got.spans == want_spans
            assert got.declared_bytes == want_bytes
