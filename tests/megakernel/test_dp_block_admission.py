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
import inspect
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import _patch_vllm_same_step_prefix_hits
from vllm_torchtpu.megakernel.dp_blocks import (
    SHARED,
    AttentionDpKVCacheCoordinator,
    attention_dp_coordinator,
    candidate_groups,
    choose_group,
)

BLOCK = 16
PHYSICAL = 64
MLA, KDA = 0, 1


def _kv_cache_config() -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=PHYSICAL,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["mla"],
                FullAttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            KVCacheGroupSpec(
                ["kda"],
                MambaSpec(
                    block_size=BLOCK,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode="align",
                ),
            ),
        ],
    )


def _manager(
    kv_cache_config: KVCacheConfig | None = None, **settings
) -> KVCacheManager:
    kv_cache_config = kv_cache_config or _kv_cache_config()
    settings = {"groups": 2, "max_num_seqs": 4, **settings}
    with attention_dp_coordinator(kv_cache_config, **settings):
        return KVCacheManager(
            kv_cache_config,
            max_model_len=4096,
            scheduler_block_size=BLOCK,
            hash_block_size=BLOCK,
        )


def _request(request_id: str, num_tokens: int, token_id: int = 1) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=[token_id] * num_tokens,
        sampling_params=SamplingParams(ignore_eos=True, max_tokens=32),
        pooling_params=None,
        client_index=0,
        priority=0,
        arrival_time=0.0,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _admit(manager: KVCacheManager, request: Request, **kwargs):
    blocks, num_local, _ = manager.get_computed_blocks(request)
    return manager.allocate_slots(
        request,
        request.num_tokens - num_local,
        num_new_computed_tokens=num_local,
        new_computed_blocks=blocks,
        **kwargs,
    )


def _load(manager: KVCacheManager, request: Request, asynchronous: bool = True):
    """Allocate a request whose first two blocks a KV transfer writes."""
    return manager.allocate_slots(
        request,
        8,
        num_external_computed_tokens=2 * BLOCK,
        delay_cache_blocks=asynchronous,
        skip_zeroing_group_ids=(MLA, KDA) if asynchronous else (),
    )


def _regions(manager: KVCacheManager, request: Request) -> set[int]:
    pool = manager.block_pool
    return {pool.region_of(i) for i in manager.get_block_ids(request.request_id)[MLA]}


def _free(manager: KVCacheManager) -> list[int]:
    return [manager.block_pool.free_in(region) for region in range(3)]


@pytest.mark.parametrize(
    ("active", "cap", "expected"),
    [
        ([0, 0], 2, [0, 1]),
        ([1, 0], 2, [1]),
        ([2, 1], 2, [1]),
        ([2, 3], 2, [0]),
    ],
)
def test_candidate_groups_are_the_least_loaded_below_the_cap(active, cap, expected):
    assert candidate_groups(active, cap) == expected


def test_choose_group_prefers_the_prefix_hit_then_free_blocks():
    assert choose_group([0, 1], hits=[0, 32], free=[9, 1]) == 1
    assert choose_group([0, 1], hits=[0, 0], free=[1, 9]) == 1
    assert choose_group([0, 1], hits=[0, 0], free=[5, 5]) == 0


def test_only_the_named_kv_cache_config_gets_the_attention_dp_coordinator():
    other = _kv_cache_config()
    with attention_dp_coordinator(_kv_cache_config(), groups=2, max_num_seqs=4):
        manager = KVCacheManager(
            other, max_model_len=4096, scheduler_block_size=BLOCK, hash_block_size=BLOCK
        )
    assert type(manager.coordinator) is HybridKVCacheCoordinator
    assert isinstance(_manager().coordinator, AttentionDpKVCacheCoordinator)


def test_requests_balance_and_keep_one_region():
    manager = _manager()
    pool = manager.block_pool
    free = _free(manager)
    requests = [_request(f"r{i}", 40, token_id=i + 1) for i in range(4)]
    for request in requests:
        assert _admit(manager, request) is not None
    assert [_regions(manager, r) for r in requests] == [{1}, {2}, {1}, {2}]
    assert pool.get_usage() > 0
    for request in requests:
        manager.free(request)
    assert _free(manager) == free
    assert pool.get_usage() == 0
    managers = manager.coordinator.single_type_managers
    assert len(dict.fromkeys(m.block_pool for m in managers)) == 1
    assert manager.reset_prefix_cache()


def test_fewer_request_slots_than_groups_are_refused():
    with pytest.raises(ValueError, match="max-num-seqs"):
        _manager(max_num_seqs=1)


def test_requests_wait_while_every_group_is_at_the_cap():
    manager = _manager(max_num_seqs=2)
    first, second, third = (_request(f"r{i}", 40, token_id=i + 1) for i in range(3))
    assert _admit(manager, first) is not None
    assert _admit(manager, second) is not None
    assert _admit(manager, third) is None
    manager.free(first)
    assert _admit(manager, third) is not None
    assert _regions(manager, third) == {1}


def test_lookups_read_one_group_and_prefer_its_longer_hit():
    manager = _manager()
    coordinator = manager.coordinator
    short, long = _request("short", BLOCK), _request("long", 2 * BLOCK)
    assert _admit(manager, short) is not None
    assert _admit(manager, long) is not None
    assert (_regions(manager, short), _regions(manager, long)) == ({1}, {2})
    manager.free(short)
    manager.free(long)
    manager.new_step_starts()

    # Group 0 caches the first block of the prefix, group 1 the first two.
    request = _request("request", 3 * BLOCK)
    max_length = request.num_tokens - 1
    blocks, hits = coordinator.find_longest_cache_hit_per_group(
        request.block_hashes, max_length
    )
    assert hits[MLA] == 2 * BLOCK
    assert {manager.block_pool.region_of(b.block_id) for b in blocks[MLA]} == {2}
    blocks, hit, _ = coordinator.find_longest_cache_hit(
        request.block_hashes, max_length
    )
    assert hit == 2 * BLOCK
    assert {manager.block_pool.region_of(b.block_id) for b in blocks[MLA]} == {2}
    assert _admit(manager, request) is not None
    assert _regions(manager, request) == {2}

    # Group 1 is busier now: the lookup reads group 0's shorter hit only.
    _, hits = coordinator.find_longest_cache_hit_per_group(
        request.block_hashes, max_length
    )
    assert hits[MLA] == BLOCK
    assert manager.block_pool.group is None


def test_same_step_unwritten_blocks_are_not_hit(monkeypatch):
    for name in ("_insert_block_hash", "get_cached_block"):
        monkeypatch.setattr(BlockPool, name, inspect.unwrap(getattr(BlockPool, name)))
    monkeypatch.setattr(Scheduler, "schedule", lambda self, *args, **kwargs: None)
    _patch_vllm_same_step_prefix_hits()
    manager = _manager()
    step = SimpleNamespace(kv_cache_manager=manager)
    Scheduler.schedule(step)
    filler = _request("filler", 2 * BLOCK)
    assert _admit(manager, filler) is not None
    manager.free(filler)
    assert manager.get_computed_blocks(_request("same_step", 3 * BLOCK))[1] == 0
    Scheduler.schedule(step)
    assert manager.get_computed_blocks(_request("next_step", 3 * BLOCK))[1] == 2 * BLOCK


def test_preempted_request_can_resume_in_another_group():
    manager = _manager()
    requests = [_request(f"r{i}", 40, token_id=i + 1) for i in range(3)]
    for request in requests:
        assert _admit(manager, request) is not None
    manager.free(requests[1])
    first = requests[0]
    manager.free(first)
    first.status, first.num_computed_tokens = RequestStatus.PREEMPTED, 0
    assert _admit(manager, first) is not None
    assert _regions(manager, first) == {2}


@pytest.mark.parametrize(
    "failed, valid_tokens", [(False, 2 * BLOCK), (True, BLOCK), (True, 0)]
)
def test_async_load_holds_twins_until_the_scheduler_ends_it(failed, valid_tokens):
    manager = _manager()
    coordinator = manager.coordinator
    request = _request("load", 40)
    needed = coordinator.get_num_blocks_to_allocate(
        "load", 2 * BLOCK + 8, ((), ()), 0, 2 * BLOCK, 0, 2 * BLOCK + 8
    )
    assert (
        needed
        == HybridKVCacheCoordinator.get_num_blocks_to_allocate(
            coordinator, "load", 2 * BLOCK + 8, ((), ()), 0, 2 * BLOCK, 0, 2 * BLOCK + 8
        )
        + 2
    )
    free = _free(manager)
    assert _load(manager, request) is not None
    rows = [i % PHYSICAL for i in manager.get_block_ids("load")[MLA]]
    twins = coordinator._twins["load"]
    assert [twin.block_id % PHYSICAL for twin in twins] == rows[:2]
    assert {manager.block_pool.region_of(twin.block_id) for twin in twins} == {2}
    assert _free(manager)[2] == free[2] - 2
    request.num_computed_tokens = valid_tokens
    scheduler = SimpleNamespace(
        connector=object(),
        kv_cache_manager=manager,
        failed_recving_kv_req_ids={"load"} if failed else set(),
        finished_recving_kv_req_ids={"load"},
        needs_kv_cache_zeroing=False,
        _mark_prefix_replay=lambda *args, **kwargs: 0,
        _load_restores_replay_window=lambda request: False,
    )
    Scheduler._update_waiting_for_remote_kv(scheduler, request)
    assert _free(manager)[2] == free[2]
    assert "load" not in coordinator._twins


def test_inline_load_holds_twins_until_freed():
    manager = _manager()
    request = _request("load", 40)
    free = _free(manager)
    assert _load(manager, request, asynchronous=False) is not None
    manager.cache_blocks(request, request.num_tokens)
    assert _free(manager)[2] == free[2] - 2
    manager.free(request)
    assert _free(manager) == free


def test_freeing_a_loading_request_frees_its_twins():
    manager = _manager()
    pool = manager.block_pool
    free = _free(manager)
    request = _request("free", 40)
    assert _load(manager, request) is not None
    manager.free(request)
    assert _free(manager) == free
    request = _request("pop", 40)
    assert _load(manager, request) is not None
    twins = list(manager.coordinator._twins["pop"])
    blocks = manager.pop_blocks_for_free(request)
    # Freed in reverse order: the twins after the request's blocks.
    assert blocks[: len(twins)] == twins[::-1]
    pool.free_blocks(reversed(blocks))
    assert _free(manager) == free


def _cache_a_prefix_in_group_1(manager: KVCacheManager) -> set[int]:
    """Group 1 caches a two-block prefix in the rows group 0's allocations
    take first; returns the rows."""
    filler, cached = _request("filler", 8, token_id=2), _request("cached", 2 * BLOCK)
    assert _admit(manager, filler) is not None
    assert _admit(manager, cached) is not None
    assert _regions(manager, cached) == {2}
    rows = {i % PHYSICAL for i in manager.get_block_ids("cached")[MLA]}
    manager.free(cached)
    manager.free(filler)
    manager.new_step_starts()
    return rows


def test_load_takes_rows_the_other_group_caches_nothing_in_first():
    manager = _manager()
    cached_rows = _cache_a_prefix_in_group_1(manager)
    head = manager.block_pool.queues[1].fake_free_list_head.next_free_block
    assert head.block_id % PHYSICAL in cached_rows

    request = _request("load", 40, token_id=3)
    assert _load(manager, request) is not None
    assert _regions(manager, request) == {1}
    twins = manager.coordinator._twins["load"]
    assert cached_rows.isdisjoint(twin.block_id % PHYSICAL for twin in twins)
    # A request of the other group still hits the prefix.
    assert manager.get_computed_blocks(_request("again", 3 * BLOCK))[1] == 2 * BLOCK


def test_load_takes_the_other_group_cached_rows_when_no_others_are_free():
    manager = _manager()
    pool = manager.block_pool
    cached_rows = _cache_a_prefix_in_group_1(manager)
    # Group 0 keeps every row but the two of group 1's prefix and one more.
    pool.group = 0
    held = pool.get_new_group_blocks(pool.free_in(1))
    pool.group = None
    spare = held[-1].block_id % PHYSICAL
    assert spare not in cached_rows
    pool.free_blocks(b for b in held if b.block_id % PHYSICAL in {*cached_rows, spare})
    running = _request("running", 8, token_id=4)
    assert _admit(manager, running) is not None
    assert _regions(manager, running) == {2}

    # The load writes two rows: the spare one and one of the prefix's.
    request = _request("load", 40, token_id=3)
    assert _load(manager, request) is not None
    assert _regions(manager, request) == {1}
    rows = {twin.block_id % PHYSICAL for twin in manager.coordinator._twins["load"]}
    assert spare in rows and len(rows & cached_rows) == 1


def test_load_does_not_pair_the_rows_of_its_own_prefix_hit():
    manager = _manager()
    pool = manager.block_pool
    cached = _request("cached", 2 * BLOCK)
    assert _admit(manager, cached) is not None
    assert _regions(manager, cached) == {1}
    manager.free(cached)
    manager.new_step_starts()
    # Group 1 keeps every row but the cached prefix's two and one more.
    pool.group = 1
    prefix_rows = pool.get_new_group_blocks(2)
    held = pool.get_new_group_blocks(pool.free_in(2) - 1)
    pool.group = None
    pool.free_blocks(prefix_rows)

    request = _request("request", 4 * BLOCK + 8)
    blocks, num_local, _ = manager.get_computed_blocks(request)
    assert num_local == 2 * BLOCK

    def load():
        return manager.allocate_slots(
            request,
            8,
            num_new_computed_tokens=num_local,
            new_computed_blocks=blocks,
            num_external_computed_tokens=2 * BLOCK,
            delay_cache_blocks=True,
            skip_zeroing_group_ids=(MLA, KDA),
        )

    # The load writes two rows; one is free in both groups besides the hit's.
    assert load() is None
    pool.free_blocks(held[:1])
    assert load() is not None
    assert _regions(manager, request) == {1}
    hit_rows = {block.block_id % PHYSICAL for block in blocks.blocks[MLA]}
    twins = manager.coordinator._twins["request"]
    assert len(twins) == 2
    assert hit_rows.isdisjoint(twin.block_id % PHYSICAL for twin in twins)


def test_full_region_rejects_its_group_request_while_the_other_has_room():
    manager = _manager()
    pool = manager.block_pool
    request = _request("grow", 40)
    assert _admit(manager, request) is not None
    pool.group = 0
    pool.get_new_group_blocks(pool.free_in(1))
    pool.group = None
    request.num_computed_tokens = request.num_tokens
    request.append_output_token_ids([1] * 2 * BLOCK)
    assert pool.free_in(2) > 0 and pool.free_in(SHARED) > 0
    assert manager.allocate_slots(request, 2 * BLOCK) is None


def test_mla_pages_outside_a_group_are_refused():
    manager = _manager()
    request = _request("cached", 40)
    assert _admit(manager, request) is not None
    pool = manager.block_pool
    with pytest.raises(RuntimeError, match="outside a DP group"):
        pool.get_cached_block(request.block_hashes[0], [MLA])
    with pytest.raises(RuntimeError, match="outside a DP group"):
        pool.get_new_group_blocks(1)
