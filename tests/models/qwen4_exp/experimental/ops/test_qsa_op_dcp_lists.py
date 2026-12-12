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
"""Row routing of the QSA DCP list exchanges (`_gathered_lists`,
`_shard_merged_blocks`): which rank's top-k list lands on which token row.

A fake process group replays the per-rank all-gathers on CPU: every rank runs
the helper, and each `all_gather` returns the matching call's inputs of the
group's ranks in rank order. A few passes settle chained gathers.
"""

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental.ops import qsa_op


class _FakeGroups:
    """Fake groups; `group(members)` makes one whose `members(rank)` are its ranks."""

    def __init__(self):
        self.prev, self.cur = {}, {}
        self.rank = 0
        self.calls = 0

    def group(self, members):
        fake = self

        class Group:
            def all_gather(self, x, dim):
                assert dim == 0
                key = (fake.rank, fake.calls)
                fake.calls += 1
                fake.cur[key] = x
                ranks = members(fake.rank)
                parts = [fake.prev.get((r, key[1]), x) for r in ranks]
                return torch.cat(parts, dim=0)

        return Group()

    def run(self, world, fn, passes=3):
        out = None
        for _ in range(passes):
            out = []
            for rank in range(world):
                self.rank, self.calls = rank, 0
                out.append(fn(rank))
            self.prev, self.cur = self.cur, {}
        return out


def _lists(rank, rows, k):
    """Rank `rank`'s lists: values and ids naming (rank, row, j)."""
    ids = (rank * 10_000 + torch.arange(rows)[:, None] * 100 + torch.arange(k)).to(
        torch.int32
    )
    return ids.to(torch.float32) + 0.5, ids


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("pairs", [1, 4])  # 1: the pair group; 4: the TP8 group
def test_gathered_lists_token_order(monkeypatch, packed, pairs):
    monkeypatch.setitem(qsa_op._OPTIONS, "VLLM_TPU_QSA_DCP_PACK_LISTS", packed)
    size, rows, k = 2, 6, 4
    tokens = pairs * rows - 3  # padded last shard
    world = pairs * size
    fake = _FakeGroups()
    group = fake.group(lambda rank: list(range(world)))

    def fn(rank):
        vals, pos = _lists(rank, rows, k)
        return qsa_op._gathered_lists(vals, pos, group, size, tokens)

    results = fake.run(world, fn)
    assert fake.calls == (1 if packed else 2)  # packed: one all_gather per rank
    for vals_out, pos_out in results:
        assert vals_out.shape == pos_out.shape == (size, tokens, k)
        assert vals_out.dtype == torch.float32 and pos_out.dtype == torch.int32
        for d in range(size):
            # DCP rank d's lists over the pairs' token shards, in token order.
            want = torch.cat([_lists(p * size + d, rows, k)[1] for p in range(pairs)])
            assert torch.equal(pos_out[d], want[:tokens])
            assert torch.equal(vals_out[d], want[:tokens].to(torch.float32) + 0.5)


def test_shard_merged_blocks_token_order():
    size, pairs, rows, k, block_topk = 2, 4, 6, 4, 3
    part = rows // size
    world = pairs * size
    tokens = pairs * rows - 1
    fake = _FakeGroups()
    tp_group = fake.group(lambda rank: list(range(world)))
    pair_group = fake.group(lambda rank: [rank // size * size + d for d in range(size)])

    def merge(vals, pos, block_topk):
        # Every DCP rank's lists of this rank's rows: [size, part, k] ->
        # [part, block_topk], with the values riding along their ids.
        assert vals.shape == pos.shape == (size, part, k)
        assert vals.dtype == torch.float32 and pos.dtype == torch.int32
        assert torch.equal(vals, pos.to(torch.float32) + 0.5)
        return (pos[0] + 2 * pos[1])[:, :block_topk]

    def fn(rank):
        vals, pos = _lists(rank, rows, k)
        return qsa_op._shard_merged_blocks(
            merge,
            vals,
            pos,
            torch.tensor(rank % size),
            tp_group,
            pair_group,
            size,
            tokens,
            block_topk,
        )

    # Pair p's DCP ranks hold the lists of p's token shard; in token order:
    want = torch.cat(
        [
            _lists(p * size, rows, k)[1] + 2 * _lists(p * size + 1, rows, k)[1]
            for p in range(pairs)
        ]
    )
    want = want[:tokens, :block_topk]
    for blocks in fake.run(world, fn):
        assert torch.equal(blocks, want)
