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
"""PP x DCP stage rank -> larger-DCP decode at an interleave below the page."""

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_glm_pp_dcp_row_spans,
)


def _owner_tokens(num_tokens, interleave, dcp, rank):
    """Global token ids a DCP rank holds, in its local order."""
    return [t for t in range(num_tokens) if (t // interleave) % dcp == rank]


def _source_pages(
    num_tokens, page_tokens, interleave, dcp, rank, tok_bytes, num_blocks
):
    """One rank's pages; each token's bytes hold its id + 1 (0 = unwritten)."""
    pages = np.zeros((num_blocks, page_tokens * tok_bytes), np.int64)
    for local, tok in enumerate(_owner_tokens(num_tokens, interleave, dcp, rank)):
        page, slot = divmod(local, page_tokens)
        pages[page, slot * tok_bytes : (slot + 1) * tok_bytes] = tok + 1
    return pages


def _transfer(
    num_tokens, page_tokens, interleave, src_dcp, dst_dcp, tok_bytes, tag, row_bytes
):
    num_blocks = -(-num_tokens // (page_tokens * src_dcp))
    live = page_tokens * tok_bytes
    dst = {}
    for rank in range(src_dcp):
        src = _source_pages(
            num_tokens, page_tokens, interleave, src_dcp, rank, tok_bytes, num_blocks
        )
        reg = lower_glm_pp_dcp_row_spans(
            tag=tag,
            num_tokens=num_tokens,
            page_tokens=page_tokens,
            src_dcp_size=src_dcp,
            src_dcp_rank=rank,
            dst_dcp_size=dst_dcp,
            interleave_tokens=interleave,
            live_bytes_per_block=live,
            row_bytes=row_bytes,
            block_ids=list(range(num_blocks)),
        )
        for span in reg.spans:
            unit = span.dst_unit_ordinal or 0
            buf = dst.setdefault(unit, {})
            data = src[
                span.src_block_ordinal,
                span.src_offset_bytes : span.src_offset_bytes + span.size_bytes,
            ]
            for i, v in enumerate(data):
                buf[span.dst_offset_bytes + i] = int(v)
    return dst


@pytest.mark.parametrize("src_dcp,dst_dcp", [(4, 8), (2, 8), (4, 4), (2, 4), (1, 8)])
@pytest.mark.parametrize("num_tokens", [1, 3, 4, 17, 63, 64, 65, 200, 511, 1000])
def test_every_decode_rank_gets_its_tokens_in_order(src_dcp, dst_dcp, num_tokens):
    page_tokens, interleave, tok_bytes = 16, 4, 3
    dst = _transfer(
        num_tokens,
        page_tokens,
        interleave,
        src_dcp,
        dst_dcp,
        tok_bytes,
        "mla.nope.l3",
        row_bytes=tok_bytes,
    )
    for d in range(dst_dcp):
        want = _owner_tokens(num_tokens, interleave, dst_dcp, d)
        got = dst.get(d, {})
        for local, tok in enumerate(want):
            for b in range(tok_bytes):
                assert got.get(local * tok_bytes + b) == tok + 1, (d, local, tok)


def test_packed_rope_chunks_are_half_rows():
    # Eight 2-byte tokens per row, interleave 4: each chunk is half a row.
    page_tokens, interleave, tok_bytes = 16, 4, 2
    dst = _transfer(
        200,
        page_tokens,
        interleave,
        4,
        8,
        tok_bytes,
        "mla.rope.l0",
        row_bytes=8 * tok_bytes,
    )
    for d in range(8):
        for local, tok in enumerate(_owner_tokens(200, interleave, 8, d)):
            assert dst[d][local * tok_bytes] == tok + 1


def test_indexer_rows_below_interleave_are_rejected():
    with pytest.raises(ValueError, match="whole packed rows"):
        lower_glm_pp_dcp_row_spans(
            tag="dsa.idx.l0",
            num_tokens=64,
            page_tokens=16,
            src_dcp_size=4,
            src_dcp_rank=0,
            dst_dcp_size=8,
            interleave_tokens=4,
            live_bytes_per_block=16 * 4,
            row_bytes=8 * 4,
            block_ids=[0],
        )


def test_each_destination_rank_gets_equal_chunks():
    reg = lower_glm_pp_dcp_row_spans(
        tag="mla.nope.l0",
        num_tokens=1000,
        page_tokens=16,
        src_dcp_size=4,
        src_dcp_rank=1,
        dst_dcp_size=8,
        interleave_tokens=4,
        live_bytes_per_block=16 * 3,
        row_bytes=3,
        block_ids=list(range(16)),
    )
    units = [s.dst_unit_ordinal for s in reg.spans]
    assert sorted(set(units)) == [1, 5]
    assert units.count(1) == units.count(5)
