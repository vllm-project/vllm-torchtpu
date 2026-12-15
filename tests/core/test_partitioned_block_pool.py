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
"""Request-owned KV blocks (`core.partitioned_block_pool`): every block of a
request comes from its owner partition, frees go home, the free count during
an allocation is the owner's, owners balance free blocks and the cap."""

import pytest

from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool


def _pool(blocks=64, parts=8, cap=0):
    return PartitionedBlockPool(
        blocks, False, 16, partitions=parts, max_requests_per_partition=cap
    )


def test_blocks_stay_in_owner_partition():
    pool = _pool()
    n = pool.blocks_per_partition
    got = {}
    for r in range(8):
        with pool.for_request(f"r{r}") as p:
            got[r] = (p, pool.get_new_blocks(3))
    assert sorted(p for p, _ in got.values()) == list(range(8))
    for p, blocks in got.values():
        assert {b.block_id // n for b in blocks} == {p}
        assert all(b.block_id != 0 for b in blocks)  # the null block


def test_free_count_is_the_owners_and_frees_go_home():
    pool = _pool()
    with pool.for_request("a") as p:
        before = pool.get_num_free_blocks()
        blocks = pool.get_new_blocks(before)
        assert pool.get_num_free_blocks() == 0
        with pytest.raises(ValueError):
            pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 63 - before  # all partitions, outside
    pool.free_blocks(blocks)
    with pool.for_request("a"):
        assert pool.get_num_free_blocks() == before
    assert pool.owner["a"] == p
    pool.release("a")
    assert "a" not in pool.owner and sum(pool.requests) == 0


def test_owner_balances_requests_then_free_blocks_and_cap():
    pool = _pool(cap=2)
    with pool.for_request("big") as p_big:
        pool.get_new_blocks(6)
    owners = []
    for r in range(15):
        with pool.for_request(f"s{r}") as p:
            owners.append(p)
            pool.get_new_blocks(1)
    # Count first: one request per partition, the emptied partition last
    # among equals; nobody passes the cap of 2.
    assert sorted(owners[:7]) == sorted(set(range(8)) - {p_big})
    assert max(pool.requests) == 2


def test_uneven_split_floors_and_tail_is_unused():
    pool = PartitionedBlockPool(60, False, 16, partitions=8)
    assert pool.blocks_per_partition == 7
    ids = set()
    for r in range(8):
        with pool.for_request(f"r{r}"):
            ids |= {b.block_id for b in pool.get_new_blocks(pool.get_num_free_blocks())}
    assert max(ids) < 56


def test_prefix_hits_only_on_the_owner():
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    pool = PartitionedBlockPool(64, True, 16, partitions=8)
    with pool.for_request("a") as pa:
        (blk,) = pool.get_new_blocks(1)
    key = b"h" * 32
    pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(key, 0), blk)
    with pool.for_request("a"):
        assert pool.get_cached_block(key, [0]) == [blk]
    with pool.for_request("b") as pb:
        assert pb != pa
        assert pool.get_cached_block(key, [0]) is None


def test_step_token_cap_per_owner():
    # 8 partitions, budget 1024 -> 128 rows per owner per step; 10 request
    # slots x 4 decode rows = 40 reserved out of the prefill share.
    pool = _pool(parts=8, cap=10)
    pool.set_step_token_cap(1024, decode_rows=4)
    pool.begin_step()
    pool.owner.update(a=0, b=0, c=1, d=0)
    assert pool.take_step_tokens("a", 4) == 4  # decode rows: always
    assert pool.take_step_tokens("b", 8192) == 128 - 40 - 4  # prefill chunk cut
    assert pool.take_step_tokens("d", 500) == 0  # owner 0 has no prefill share left
    assert pool.take_step_tokens("d", 3) == 3  # a decode still fits
    assert pool.take_step_tokens("c", 8192) == 88  # owner 1 has its own share
    pool.begin_step()
    assert pool.take_step_tokens("b", 8192) == 88
    # No cap installed: unchanged.
    plain = _pool()
    assert plain.take_step_tokens("x", 8192) == 8192


def test_scheduler_hook_caps_owner_rows():
    import types

    from vllm_torchtpu.core import partitioned_block_pool as pbp
    from vllm_torchtpu.core.prefix_aware_scheduler import _PrefixAwareMixin

    pool = _pool(parts=8, cap=10)
    pool.set_step_token_cap(1024, decode_rows=4)
    pool.begin_step()

    class Base:
        def _reserve_prefill_lookahead(self, request, num_computed, n):
            return n

    class S(_PrefixAwareMixin, Base):
        pass

    s = S.__new__(S)
    s.kv_cache_manager = types.SimpleNamespace(block_pool=pool)
    assert pbp.pool_of(s.kv_cache_manager) is pool
    req = types.SimpleNamespace(request_id="r")
    assert s._reserve_prefill_lookahead(req, 0, 8192) == 88
    s.kv_cache_manager = types.SimpleNamespace(block_pool=None)
    assert s._reserve_prefill_lookahead(req, 0, 8192) == 8192
