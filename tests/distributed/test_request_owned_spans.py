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
"""Request-owned destination spans: every producer rank's pages land on the
owner unit, page c at offset c * page bytes, covering the request once."""

import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_request_owned_spans,
)

PAGE, DCP, LIVE = 128, 8, 1000


@pytest.mark.parametrize("num_tokens", [1, 127, 128, 1025, 8 * 128 * 3 + 5])
def test_pages_cover_request_once_on_owner(num_tokens):
    pages = -(-num_tokens // PAGE)
    blocks = -(-num_tokens // (PAGE * DCP))
    offsets = []
    for r in range(DCP):
        reg = lower_request_owned_spans(
            tag="kv", num_tokens=num_tokens, page_tokens=PAGE, dcp_size=DCP,
            transfer_rank=r, owner_unit=5, live_bytes_per_block=LIVE,
            block_ids=list(range(10, 10 + blocks)),
        )  # fmt: skip
        assert reg.dst_space_version == 1
        for sp in reg.spans:
            assert sp.dst_unit_ordinal == 5 and sp.size_bytes == LIVE
            c = sp.src_block_ordinal * DCP + r
            assert sp.dst_offset_bytes == c * LIVE
            offsets.append(sp.dst_offset_bytes)
    assert sorted(offsets) == [c * LIVE for c in range(pages)]


def test_rejects_wrong_block_count():
    with pytest.raises(ValueError):
        lower_request_owned_spans(
            tag="kv", num_tokens=2048, page_tokens=PAGE, dcp_size=DCP, transfer_rank=0,
            owner_unit=0, live_bytes_per_block=LIVE, block_ids=[1],
        )  # fmt: skip
