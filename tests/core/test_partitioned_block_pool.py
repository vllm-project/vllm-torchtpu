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
    # prefill chunk cut; the decode already taken comes out of the reserve
    assert pool.take_step_tokens("b", 8192) == 128 - 4 - (40 - 4)
    assert pool.take_step_tokens("d", 500) == 0  # owner 0 has no prefill share left
    assert pool.take_step_tokens("d", 3) == 3  # a decode still fits
    assert pool.take_step_tokens("c", 8192) == 88  # owner 1 has its own share
    pool.begin_step()
    assert pool.take_step_tokens("b", 8192) == 88
    # No cap installed: unchanged.
    plain = _pool()
    assert plain.take_step_tokens("x", 8192) == 8192


def test_full_decode_reserve_leaves_prefill_room():
    # Budget 512 over 8 owners = 64 rows, 8 decode rows, 10 slots -> reserve
    # min(80, 32) = 32. An owner with 4 scheduled decodes (32 rows, the whole
    # reserve) must still give a waiting request the other 32 rows: before,
    # the decodes counted twice (in the reserve and in the rows used) and it
    # got 0 every step (DDP3 hang).
    pool = _pool(parts=8, cap=10)
    pool.set_step_token_cap(512, decode_rows=8)
    pool.begin_step()
    pool.owner.update({f"r{i}": 0 for i in range(5)})
    for i in range(4):
        assert pool.take_step_tokens(f"r{i}", 8) == 8
    assert pool.take_step_tokens("r4", 144) == 32
    assert pool._step_tokens[0] == 64
    # No decodes yet: the reserve holds.
    pool.begin_step()
    assert pool.take_step_tokens("r4", 144) == 32
    # A preempted decode gives its rows back to the reserve as well.
    pool.begin_step()
    for i in range(4):
        pool.take_step_tokens(f"r{i}", 8)
    pool.release("r3")
    assert pool._step_decode_tokens[0] == 24
    assert pool.take_step_tokens("r4", 144) == 64 - 24 - (32 - 24)


def test_bucket_cap_defers_the_ninth_decode_on_one_owner():
    # The 12-17 gate crash: 9 decodes on one owner pad a step to 8 x 9 x 8 =
    # 576 tokens > the 512 bucket. Bucket 512 / 8 owners = 64 tokens = 8
    # decodes of 8 rows: the 9th is deferred (0 tokens this step), not run.
    pool = _pool(parts=8, cap=10)
    pool.set_step_token_cap(512, decode_rows=8)
    pool.set_bucket_token_cap(512)
    pool.begin_step()
    pool.owner.update({f"r{i}": 0 for i in range(9)}, other=1)
    for i in range(8):
        assert pool.take_step_tokens(f"r{i}", 8) == 8
    assert pool.take_step_tokens("r8", 8) == 0
    # A short decode (fewer drafts) still pads to 8 rows: also deferred.
    assert pool.take_step_tokens("r8", 3) == 0
    assert pool._step_tokens[0] == 64
    assert pool.take_step_tokens("other", 8) == 8  # owner 1 unaffected
    # Next step the deferred decode runs first.
    pool.begin_step()
    assert pool.take_step_tokens("r8", 8) == 8
    # Prefill on a full owner gets nothing; on a fresh one at most 64.
    pool.begin_step()
    for i in range(8):
        pool.take_step_tokens(f"r{i}", 8)
    assert pool.take_step_tokens("r8", 300) == 0
    assert pool.take_step_tokens("other", 300) <= 64


def test_bucket_cap_without_step_cap():
    # No per-owner request cap either (this tree's step slots would stop
    # owner 2 at 10 requests): only the bucket cap binds.
    pool = _pool(parts=8, cap=0)
    pool.set_bucket_token_cap(512)
    pool.begin_step()
    # No step cap installed: decode_rows stays 1, so 64 one-row decodes fit.
    pool.owner.update({f"r{i}": 2 for i in range(65)})
    assert [pool.take_step_tokens(f"r{i}", 1) for i in range(65)] == [1] * 64 + [0]
    pool.begin_step()
    pool.owner["p"] = 3
    assert pool.take_step_tokens("p", 500) == 64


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


# Prefix affinity (`PartitionedBlockPool.assign` with a slack).


def _req(rid, num_tokens=1000):
    import types

    return types.SimpleNamespace(request_id=rid, num_tokens=num_tokens)


def _affine_pool(slack, hits, parts=4, cap=0, blocks=64, need=None):
    """``hits[(request_id, partition)]`` = cached prefix tokens."""
    pool = PartitionedBlockPool(
        blocks, False, 16, partitions=parts, max_requests_per_partition=cap,
        affinity_slack=slack,
    )
    pool.prefix_hit = lambda r: hits.get((r.request_id, pool.current), 0)
    pool.blocks_needed = need
    return pool


def _load(pool, counts):
    for p, n in enumerate(counts):
        for k in range(n):
            pool.owner[f"load{p}_{k}"] = p
            pool.requests[p] += 1


def test_affinity_picks_hit_partition_within_slack():
    pool = _affine_pool(2, {("t", 2): 640, ("t", 3): 128})
    _load(pool, [0, 1, 2, 2])
    assert pool.assign("t", _req("t")) == 2  # longest hit, 2 above the min
    assert pool.requests == [0, 1, 3, 2]


def test_affinity_ignores_hit_beyond_slack():
    pool = _affine_pool(1, {("t", 2): 640, ("t", 1): 64})
    _load(pool, [0, 1, 2, 0])
    assert pool.assign("t", _req("t")) == 1  # p2 is 2 above the min


def test_affinity_ties_go_to_fewer_requests_then_free_blocks():
    pool = _affine_pool(3, {("t", 1): 256, ("t", 2): 256, ("t", 3): 256})
    _load(pool, [0, 2, 1, 1])
    with pool._scope(2):
        pool.get_new_blocks(3)
    assert pool.assign("t", _req("t")) == 3


def test_affinity_respects_request_cap_and_free_blocks():
    pool = _affine_pool(5, {("t", 1): 640, ("t", 2): 320}, cap=2)
    _load(pool, [0, 2, 1, 0])
    assert pool.assign("t", _req("t")) == 2  # p1 full
    # p2 cannot fit the uncached rest (400 - 320 tokens = 5 blocks of 16,
    # 2 free); p3 can (15 blocks, 16 free).
    pool = _affine_pool(5, {("u", 2): 320, ("u", 3): 160}, need=lambda t: -(-t // 16))
    with pool._scope(2):
        pool.get_new_blocks(pool.get_num_free_blocks() - 2)
    assert pool.assign("u", _req("u", 400)) == 3


def test_affinity_falls_back_to_least_loaded_without_hits():
    pool = _affine_pool(2, {})
    _load(pool, [1, 0, 1, 1])
    assert pool.assign("t", _req("t")) == 1
    # No request object (e.g. a running request's step cap): least-loaded too.
    assert pool.assign("x") == 1  # p0 holds the null block: fewer free


def test_affinity_off_is_the_old_rule():
    hits = {(f"r{r}", (r * 3 + 1) % 4): 999 for r in range(12)}
    old = _affine_pool(-1, hits, cap=4)
    ref = _pool(blocks=64, parts=4, cap=4)
    for r in range(12):
        with old.for_request(f"r{r}", _req(f"r{r}")) as a:
            old.get_new_blocks(r % 3 + 1)
        with ref.for_request(f"r{r}") as b:
            ref.get_new_blocks(r % 3 + 1)
        assert a == b
    assert old.owner == ref.owner and old.requests == ref.requests


def test_affinity_slack_from_config():
    import types

    from vllm_torchtpu.core.partitioned_block_pool import (
        AFFINITY_OFF,
        affinity_slack_from_config,
    )

    def cfg(**kw):
        return types.SimpleNamespace(additional_config=kw)

    assert affinity_slack_from_config(cfg()) == AFFINITY_OFF
    none = types.SimpleNamespace(additional_config=None)
    assert affinity_slack_from_config(none) == AFFINITY_OFF
    assert affinity_slack_from_config(cfg(kv_rank_prefix_affinity_slack=2)) == 2
    assert affinity_slack_from_config(cfg(kv_rank_prefix_affinity_slack=0)) == 0
    assert affinity_slack_from_config(cfg(kv_rank_prefix_affinity_slack="3")) == 3
    for off in (-1, "off", "OFF"):
        assert affinity_slack_from_config(cfg(kv_rank_prefix_affinity_slack=off)) == AFFINITY_OFF
    for bad in (-2, 1.5, True, "x"):
        with pytest.raises(ValueError):
            affinity_slack_from_config(cfg(kv_rank_prefix_affinity_slack=bad))


def test_install_scopes_affinity_through_real_lookup():
    """`install` wires the coordinator's lookup; a block cached on one
    partition draws the next turn there."""
    import types

    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.core import partitioned_block_pool as pbp

    base = PartitionedBlockPool(64, True, 16, partitions=1)

    class Coord:
        block_pool = base
        spec = types.SimpleNamespace(block_size=16)
        kv_cache_config = types.SimpleNamespace(
            kv_cache_groups=[types.SimpleNamespace(kv_cache_spec=spec)]
        )

        def find_longest_cache_hit(self, hashes, max_len):
            n = 0
            for h in hashes:
                if (n + 1) * 16 > max_len:
                    break
                if self.block_pool.get_cached_block(h, [0]) is None:
                    break
                n += 1
            return (), n * 16, 0

    calls = []
    kvm = types.SimpleNamespace(
        block_pool=base,
        enable_caching=True,
        coordinator=Coord(),
        allocate_slots=lambda r, *a, **k: calls.append(("alloc", r.request_id)),
        free=lambda r, *a, **k: None,
        get_computed_blocks=lambda r: (None, kvm.coordinator.find_longest_cache_hit(
            r.block_hashes, r.num_tokens - 1)[1]),
    )
    pbp.install(kvm, 4, 0, affinity_slack=2)
    pool = kvm.block_pool
    assert pool.blocks_needed(33) == 3
    hashes = [bytes([i]) * 32 for i in range(4)]
    # Seed a 3-block prefix on partition 2.
    pool.owner["seed"] = 2
    pool.requests[2] += 1
    with pool.for_request("seed"):
        for h, blk in zip(hashes[:3], pool.get_new_blocks(3)):
            pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(h, 0), blk)
    pool.release("seed")
    turn = types.SimpleNamespace(
        request_id="turn", num_tokens=70, block_hashes=hashes,
        skip_reading_prefix_cache=False,
    )
    assert kvm.get_computed_blocks(turn)[1] == 48
    assert pool.owner["turn"] == 2
    cold = types.SimpleNamespace(
        request_id="cold", num_tokens=70, block_hashes=[b"z" * 32],
        skip_reading_prefix_cache=False,
    )
    assert kvm.get_computed_blocks(cold)[1] == 0
    assert pool.owner["cold"] == 1  # least-loaded (p0 holds the null block)


def test_hit_counters_and_log_line(monkeypatch):
    from vllm_torchtpu.core import partitioned_block_pool as pbp

    hits = {("a", 2): 600, ("b", 1): 0, ("c", 2): 100, ("c", 0): 50}
    pool = _affine_pool(1, hits)
    pool.assign("a", _req("a", 1000))  # p2 (hit 600), moved from p1
    pool.assign("b", _req("b", 500))  # no hit: least-loaded p1
    pool.assign("c", _req("c", 200))  # p2 is 1 above the min 0: hit 100
    pool.assign("d")  # no request: not counted
    assert pool.queries == [0, 1, 2, 0]
    assert pool.query_tokens == [0, 500, 1200, 0]
    assert pool.hit_tokens == [0, 0, 700, 0]
    assert pool.moves == 2
    assert pool.stats_line() == (
        "kv_rank_partitions prefix hits: p0 0/0 (-) p1 0/500 (0.00) "
        "p2 700/1200 (0.58) p3 0/0 (-) total 700/1700 (0.41); "
        "assign slack=1 queries=3 moves=2 requests=[0, 1, 2, 1]"
    )
    # Slack off still counts (hit on the least-loaded owner), moves stay 0.
    off = _affine_pool(-1, {("a", 1): 64})
    off.assign("a", _req("a", 128))
    assert off.hit_tokens == [0, 64, 0, 0] and off.moves == 0
    assert "slack=off" in off.stats_line()
    # Logged at most once per interval, and only with new queries.
    logged = []
    monkeypatch.setattr(pbp.logger, "info", lambda fmt, *a: logged.append(fmt % a))
    t0 = pool._stats_logged_at
    assert not pool.maybe_log_stats(t0 + 1)
    assert pool.maybe_log_stats(t0 + pbp.STATS_LOG_INTERVAL_S)
    assert not pool.maybe_log_stats(t0 + 3 * pbp.STATS_LOG_INTERVAL_S)  # nothing new
    assert logged == [pool.stats_line()]


def test_owner_choice_cap_is_soft_but_a_step_holds_at_most_cap_per_owner():
    # Owner choice only prefers partitions under the cap: with every partition
    # at the cap (requests waiting for KV count too) a new request still gets
    # an owner. The step gate then bounds each owner's scheduled requests by
    # the cap, which is what sizes the per-owner page table.
    pool = _pool(parts=2, cap=2)
    for r in range(5):
        pool.assign(f"r{r}")
    assert max(pool.requests) == 3
    pool.set_step_token_cap(1024, decode_rows=4)
    pool.owner.update(a=0, b=0, c=0, d=1)
    pool.begin_step()
    assert pool.take_step_tokens("a", 4) == 4
    assert pool.take_step_tokens("b", 4) == 4
    assert pool.take_step_tokens("c", 4) == 0  # owner 0 is at its 2 requests
    assert pool.take_step_tokens("a", 4) == 4  # a scheduled request keeps going
    assert pool.take_step_tokens("d", 4) == 4  # owner 1 has its own slots
    pool.begin_step()
    assert pool.take_step_tokens("c", 4) == 4
    # A prefill cut to 0 rows takes no slot.
    pool.begin_step()
    pool.owner.update(e=1, f=1, g=1)
    pool._step_tokens[1] = 512
    assert pool.take_step_tokens("e", 8192) == 0
    assert pool.take_step_tokens("f", 4) == 4
    assert pool.take_step_tokens("g", 4) == 4
    # Without a step token cap the request gate still applies.
    gate = _pool(parts=2, cap=1)
    gate.owner.update(a=0, b=0)
    gate.begin_step()
    assert gate.take_step_tokens("a", 8192) == 8192
    assert gate.take_step_tokens("b", 8192) == 0


def test_full_owner_request_is_skipped_and_new_requests_pick_a_free_owner():
    # Every partition is at the request cap (owner 1's requests wait for
    # their KV), but only owner 0 used its step slots: a waiting request of
    # owner 0 cannot run this step, a new request goes to owner 1.
    pool = _pool(parts=2, cap=2)
    pool.owner.update(a=0, b=0, w=0, k1=1, k2=1, k3=1)
    pool.requests[:] = [3, 3]
    pool.begin_step()
    assert pool.take_step_tokens("a", 4) == 4
    assert pool.take_step_tokens("b", 4) == 4
    assert not pool.can_schedule(_req("w"))
    assert pool.can_schedule(_req("a"))  # already in the step
    assert pool.can_schedule(_req("n"))
    assert "n" not in pool.owner  # the check binds nothing
    assert pool.assign("n") == 1  # not owner 0, although 0 is not busier
    # Both owners full this step: the new request waits, still unbound.
    pool.owner.update(c=1)
    assert pool.take_step_tokens("n", 4) == 4
    assert pool.take_step_tokens("c", 4) == 4
    assert not pool.can_schedule(_req("m"))
    assert "m" not in pool.owner
    # Between steps the slots are gone: owner choice is the plain rule again.
    pool.end_step()
    assert pool.can_schedule(_req("w"))
    assert pool.preview(_req("m")) == 0


def test_running_requests_over_the_cap_warn_once_per_owner_per_interval(monkeypatch):
    import types

    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.core import partitioned_block_pool as pbp

    now = types.SimpleNamespace(t=1000.0)
    monkeypatch.setattr(pbp, "time", types.SimpleNamespace(monotonic=lambda: now.t))
    warned = []
    monkeypatch.setattr(pbp.logger, "warning", lambda fmt, *a: warned.append(a))
    running = types.SimpleNamespace(status=RequestStatus.RUNNING)
    waiting = types.SimpleNamespace(status=RequestStatus.WAITING)
    pool = _pool(parts=2, cap=1)
    pool.owner.update(a=0, b=0, c=0, x=1, y=1)
    pool.requests[:] = [3, 2]

    def step():
        pool.begin_step()
        for rid in "abcxy":
            pool.take_step_tokens(rid, 1, running)

    step()  # b and c on owner 0, y on owner 1 starve: one warning per owner
    assert [a[0] for a in warned] == [0, 1]
    assert warned[0][:4] == (0, 3, 1, 1)
    step()
    now.t += pbp.STARVED_LOG_INTERVAL_S - 1
    step()
    assert len(warned) == 2  # rate-limited
    now.t += 1
    step()
    assert [a[0] for a in warned] == [0, 1, 0, 1]
    # c in step 1, b and c in steps 2 and 3, b in step 4.
    assert warned[2][3] == 6
    # A waiting request turned away is not starvation of a running one.
    pool.begin_step()
    pool.take_step_tokens("a", 1, running)
    now.t += pbp.STARVED_LOG_INTERVAL_S
    assert pool.take_step_tokens("b", 1, waiting) == 0
    assert len(warned) == 4


def test_request_preempted_after_it_was_scheduled_leaves_the_step():
    # vLLM preempts a request that already took its rows this step (PRIORITY
    # policy, or the request itself when its allocation fails); the free
    # (`release`) gives its slot and rows back to the owner.
    pool = _pool(parts=2, cap=2)
    pool.set_step_token_cap(1024, decode_rows=1)
    pool.owner.update(a=0, b=0, c=0)
    pool.requests[:] = [3, 0]
    pool.begin_step()
    assert pool.take_step_tokens("a", 100) == 100
    assert pool.take_step_tokens("b", 1) == 1
    assert pool.take_step_tokens("c", 1) == 0
    pool.release("a")
    assert pool._step_tokens[0] == 1
    assert "a" not in pool._step_requests[0]
    assert pool.take_step_tokens("c", 1) == 1
    # Released between steps: nothing to give back, nothing breaks.
    pool.end_step()
    pool.release("b")
    assert pool._step_tokens == [0, 0]
def test_evict_decode_first_knob_keeps_blocks_home():
    """``additional_config["evict_decode_first"]`` segments each partition
    queue in place: a finished request's decode-output blocks go to the head
    of its owner's queue (reused first), prompt blocks stay behind, and no
    block leaves its partition."""
    import types

    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.core import reuse_aware_eviction as rae

    pool = PartitionedBlockPool(64, True, 16, partitions=4)
    n = pool.blocks_per_partition
    held = {}

    class Mgr:
        block_size = 16
        req_to_blocks = held

    def free(request):
        pool.free_blocks(reversed(held.pop(request.request_id)))

    kvm = types.SimpleNamespace(
        block_pool=pool,
        coordinator=types.SimpleNamespace(single_type_managers=[Mgr()]),
        free=free,
    )
    off = types.SimpleNamespace(additional_config={})
    assert not rae.enabled(off)
    assert rae.install(kvm, off) is None
    on = types.SimpleNamespace(additional_config={"evict_decode_first": True})
    assert rae.enabled(on)
    rae.install(kvm, on)
    queues = pool.free_block_queue.queues
    assert all(isinstance(q, rae.SegmentedFreeBlockQueue) for q in queues)
    assert rae.install(kvm, on) is queues[0]  # idempotent

    with pool.for_request("r") as p:
        blocks = pool.get_new_blocks(5)
    for i, b in enumerate(blocks):  # cached: hashless blocks go first anyway
        b.set_block_hash(make_block_hash_with_group_id(bytes([i + 1]) * 32, 0))
    held["r"] = blocks
    # 40 prompt tokens: blocks 0-1 are full prompt blocks, 2-4 hold the
    # prompt tail and the decode output.
    kvm.free(types.SimpleNamespace(request_id="r", num_prompt_tokens=40))
    order = [b.block_id for b in queues[p].get_all_free_blocks()]
    decode = {b.block_id for b in blocks[2:]}
    assert set(order[:3]) == decode
    assert {blocks[0].block_id, blocks[1].block_id} <= set(order[3:])
    assert all(i // n == p for i in order)
    assert all(q.decode_ids == set() for q in queues)
    for other in range(4):
        if other != p:
            assert all(
                b.block_id // n == other for b in queues[other].get_all_free_blocks()
            )


def test_least_loaded_and_affinity_balance_inflight_kv_fetches():
    """dw1024v24: when total `requests[p]` ties across partitions, prefer
    partitions with fewer pending `WAITING_FOR_REMOTE_KVS` loads so both
    `requests[p]` and `KV_fetch[p]` (hence active `Running[p]`) stay flat."""
    pool = _pool(blocks=128, parts=4, cap=8)
    _load(pool, [4, 4, 4, 4])
    # Give p1 slightly more free blocks than p2, but p1 already has 3 pending
    # KV fetches while p2 has 0 pending fetches (4 Running).
    with pool._scope(2):
        pool.get_new_blocks(2)
    fetches = [2, 3, 0, 1]
    pool.partition_inflight_kv_fetches = lambda i: fetches[i]
    # Picks p2 (0 fetches) despite p1/p3 having more free blocks.
    assert pool.assign("fresh_0", _req("fresh_0")) == 2
    # Negative control: when partition_inflight_kv_fetches is None, original
    # free-blocks tiebreak applies (p1 beats p2 which used 2 blocks).
    pool2 = _pool(blocks=128, parts=4, cap=8)
    _load(pool2, [4, 4, 4, 4])
    with pool2._scope(2):
        pool2.get_new_blocks(2)
    assert pool2.assign("fresh_nc", _req("fresh_nc")) == 1

    # Affinity slack=0 captures free hits ONLY on tied least-loaded partitions
    # and breaks ties by fewer inflight KV fetches.
    ap = _affine_pool(0, {("t", 1): 512, ("t", 2): 512, ("t", 3): 1024}, parts=4)
    _load(ap, [4, 4, 4, 5])  # p3 has longest hit but is above slack=0!
    ap_fetches = [2, 3, 0, 0]
    ap.partition_inflight_kv_fetches = lambda i: ap_fetches[i]
    # p3 ignored (requests=5 > lo+0=4); p2 beats p1 on tied hit 512 (0 < 3 fetches).
    assert ap.assign("t", _req("t")) == 2


def test_host_only_partition_and_stage3_keys_ignored_in_compile_hash():
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    for key in (
        "stage3_owned_chunk_inflight",
        "kv_rank_prefix_affinity_slack",
        "kv_rank_prefix_affinity_min_tokens",
        "kv_rank_round_robin_tiebreak",
        "kv_rank_oversize_policy",
        "kv_offload_partitioned",
        "kv_offload_tier_assign",
    ):
        assert key in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_round_robin_tiebreak_config_and_install_even_hbm_distribution():
    """Verifies kv_rank_round_robin_tiebreak config parsing and install():
    (1) When True (even with DECODE_OFFLOAD=0), 24 sequential requests spread
        uniformly [3]*8 across p0..p7 instead of dumping 100% into p1;
    (2) Negative control: default/False preserves original p1 preference;
    (3) Invalid config values fail fast with ValueError."""
    import types

    from vllm_torchtpu.core import partitioned_block_pool as pbp

    def cfg(**kw):
        return types.SimpleNamespace(additional_config=kw)

    assert pbp.round_robin_tiebreak_from_config(cfg()) is False
    assert pbp.round_robin_tiebreak_from_config(cfg(kv_rank_round_robin_tiebreak=True)) is True
    assert pbp.round_robin_tiebreak_from_config(cfg(kv_rank_round_robin_tiebreak="true")) is True
    assert pbp.round_robin_tiebreak_from_config(cfg(kv_rank_round_robin_tiebreak="0")) is False
    for bad in ("maybe", 2, -1):
        with pytest.raises(ValueError):
            pbp.round_robin_tiebreak_from_config(cfg(kv_rank_round_robin_tiebreak=bad))

    # Positive test: sequential primers populate all 8 partitions evenly.
    base_pool = PartitionedBlockPool(64, False, 16, partitions=1)
    kvm = types.SimpleNamespace(
        block_pool=base_pool,
        coordinator=None,
        watermark_blocks=16,
        get_computed_blocks=lambda req: ([], 0),
        allocate_slots=lambda req, *a, **k: None,
        free=lambda req: None,
    )
    pbp.install(kvm, partitions=8, round_robin_tiebreak=True)
    counts = [0] * 8
    for i in range(24):
        rid = f"primer-{i}"
        with kvm.block_pool.for_request(rid) as p:
            counts[p] += 1
            blks = kvm.block_pool.get_new_blocks(2)
        kvm.block_pool.free_blocks(blks)
        kvm.block_pool.release(rid)
    assert counts == [3] * 8, f"Expected uniform [3]*8, got {counts}"

    # Negative control: default round_robin_tiebreak=False piles onto p1.
    pool_off = PartitionedBlockPool(64, False, 16, partitions=8, round_robin_tiebreak=False)
    owners_off = []
    for i in range(4):
        rid = f"off-{i}"
        with pool_off.for_request(rid) as p:
            owners_off.append(p)
        pool_off.release(rid)
    assert owners_off == [1, 1, 1, 1]

