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
"""The draft vocabulary of the in-kernel draft heads (VLLM_TPU_DRAFT_VOCAB)."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel_runtime.qwen38_draft_vocab import (
    TAIL,
    draft_vocab_ids,
    draft_vocab_rows,
)


def test_off_at_zero():
    assert draft_vocab_ids(248320, 0, 8) is None


def test_lowest_ids_and_the_vocab_tail():
    ids = draft_vocab_ids(248320, 98304, 8)
    assert ids.dtype == np.int32 and len(ids) == 98304
    assert (np.diff(ids) > 0).all()  # sorted: rank slices keep the vocab order
    np.testing.assert_array_equal(ids[: 98304 - TAIL], np.arange(98304 - TAIL))
    np.testing.assert_array_equal(ids[-TAIL:], np.arange(248320 - TAIL, 248320))
    assert len(ids.reshape(8, -1)[0]) % 128 == 0


@pytest.mark.parametrize("size", [98304 + 64, TAIL, 248320, 262144])
def test_refuses_sizes_the_heads_cannot_take(size):
    with pytest.raises(ValueError):
        draft_vocab_ids(248320, size, 8)


@pytest.mark.parametrize("piece", [100, 4096])
def test_rank_rows_are_the_full_heads_rows_of_its_ids(piece):
    """Each rank's gathered rows are the full head's rows of its id slice, ids spread
    over every shard; the gather is called the same number of times on every rank."""
    ranks, shard, hidden = 8, 485, 16
    full = torch.randn(ranks * shard, hidden).to(torch.bfloat16)
    rng = np.random.default_rng(1)
    ids = np.sort(rng.choice(ranks * shard, ranks * 256, replace=False))
    calls = []
    for rank in range(ranks):
        offset = [0]

        def gather(t, rank=rank, offset=offset):
            calls.append(rank)
            p0, offset[0] = offset[0], offset[0] + len(t)
            return torch.cat(
                [full[r * shard + p0 : r * shard + p0 + len(t)] for r in range(ranks)]
            )

        rows = full[rank * shard : (rank + 1) * shard]
        got = draft_vocab_rows(rows, ids, ranks, rank, gather, piece=piece)
        want = full[torch.from_numpy(ids.reshape(ranks, -1)[rank].astype(np.int64))]
        assert torch.equal(got, want), rank
    assert len(set(calls.count(r) for r in range(ranks))) == 1
