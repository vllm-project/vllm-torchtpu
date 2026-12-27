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
"""Unit tests for dw1024v39:
1. PartitionedBlockPool `no_bucket_bump` (VLLM_TPU_KV_RANK_NO_BUCKET_BUMP=1)
   preventing 24x partition magnetization and 43% decode bucket padding waste.
2. TPURaidenConnectorWorker lockstep `VLLM_TPU_STAGE3_DRAIN_STRIDE` skipping
   redundant per-step Gloo all_reduce + Rank-0 queue scans during forward steps.
"""

from __future__ import annotations

import types
import pytest

from vllm_torchtpu.core import partitioned_block_pool as pbp


def _make_pool(
    *,
    partitions: int = 8,
    blocks_per_part: int = 200,
    affinity_slack: int = 2,
    balance_kv_slack: int = 2,
    no_bucket_bump: bool = True,
    round_robin_tiebreak: bool = True,
):
    pool = pbp.PartitionedBlockPool(
        num_gpu_blocks=partitions * blocks_per_part,
        enable_caching=True,
        hash_block_size=128,
        partitions=partitions,
        max_requests_per_partition=10,
        affinity_slack=affinity_slack,
        affinity_min_tokens=4096,
        round_robin_tiebreak=round_robin_tiebreak,
        balance_kv_slack=balance_kv_slack,
        no_bucket_bump=no_bucket_bump,
    )
    pool.blocks_needed = lambda toks: max(1, (int(toks) + 127) // 128)
    return pool


def _req(req_id: str, num_tokens: int = 8192):
    return types.SimpleNamespace(request_id=req_id, num_tokens=num_tokens)


def test_no_bucket_bump_prevents_warmup_magnetism_and_spreads_all_8_partitions():
    """With affinity_slack=2, p0 holding a 100k hit used to grab 3 requests
    before p1..p7 got 1 (3x bucket bloat). no_bucket_bump spreads [1]*8."""
    # Negative control: old behavior piles onto p0
    old_pool = _make_pool(no_bucket_bump=False)
    old_pool.prefix_hit = lambda r: 100_000 if old_pool.current == 0 else 0
    old_owners = [old_pool.assign(f"r{i}", _req(f"r{i}")) for i in range(4)]
    assert old_owners[:3] == [0, 0, 0]
    assert max(old_pool.requests) == 3

    # New behavior: spreads across all 8 partitions at max=1
    pool = _make_pool(no_bucket_bump=True)
    pool.prefix_hit = lambda r: 100_000 if pool.current == 0 else 0
    owners = [pool.assign(f"r{i}", _req(f"r{i}")) for i in range(8)]
    assert sorted(owners) == list(range(8))
    assert max(pool.requests) == 1
    assert owners[0] == 0  # First request still hits p0 when lo == hi == 0!


def test_no_bucket_bump_preserves_prefix_affinity_among_non_bumping_partitions():
    """At B=27 (requests=[4,4,4,3,3,3,3,3]), p0 has 200k hit (would bump 4->5),
    p5 has 50k hit (stays at 4). no_bucket_bump picks p5 (zero bucket bump!)."""
    pool = _make_pool(no_bucket_bump=True, blocks_per_part=2000)
    pool.requests = [4, 4, 4, 3, 3, 3, 3, 3]
    hits = {0: 200_000, 1: 150_000, 5: 50_000, 6: 20_000}
    pool.prefix_hit = lambda r: hits.get(pool.current, 0)

    owner, hit, _ = pool._choose(_req("r_new", num_tokens=200_000))
    assert owner == 5
    assert hit == 50_000

    # When lo == hi == 3, all 8 partitions bump 3->4 equally, so p0 (200k) wins!
    pool.requests = [3] * 8
    owner2, hit2, _ = pool._choose(_req("r_tied", num_tokens=200_000))
    assert owner2 == 0
    assert hit2 == 200_000


def test_no_bucket_bump_least_loaded_never_trades_bucket_bump_for_kv_work():
    """Under balance_kv_slack=2, 200k active_tokens on p1 used to beat the
    30k BALANCE_KV_BUCKET_PENALTY_TOKENS and bump p0 from 3->4. no_bucket_bump
    prioritizes new_max_req strictly over new_max_work."""
    old_pool = _make_pool(no_bucket_bump=False, affinity_slack=-1, balance_kv_slack=2)
    old_pool.requests = [3, 2, 3, 3, 3, 3, 3, 3]
    old_pool.active_tokens = [10_000, 200_000, 10_000, 10_000, 10_000, 10_000, 10_000, 10_000]
    old_choice = old_pool._least_loaded(_req("r_big", num_tokens=100_000))
    assert old_choice != 1  # Old behavior bumped a 3-req partition to 4!

    pool = _make_pool(no_bucket_bump=True, affinity_slack=-1, balance_kv_slack=2)
    pool.requests = [3, 2, 3, 3, 3, 3, 3, 3]
    pool.active_tokens = [10_000, 200_000, 10_000, 10_000, 10_000, 10_000, 10_000, 10_000]
    choice = pool._least_loaded(_req("r_big", num_tokens=100_000))
    assert choice == 1  # Keeps max_req == 3!


def test_no_bucket_bump_falls_back_cleanly_when_under_hi_cannot_fit():
    """If the only < hi partition cannot fit the request's blocks, placement
    still falls back cleanly to a fitting partition."""
    pool = _make_pool(no_bucket_bump=True, blocks_per_part=100)
    pool.requests = [2, 1, 2, 2, 2, 2, 2, 2]
    # Drain p1 so it cannot fit a 50-block (6400-token) request
    while pool.free_block_queue.queues[1].num_free_blocks > 10:
        pool.free_block_queue.queues[1].popleft()
    pool.prefix_hit = lambda r: 0
    owner, _, _ = pool._choose(_req("r_fit", num_tokens=6400))
    assert owner != 1
    assert pool.free_block_queue.queues[owner].num_free_blocks >= 50


def test_no_bucket_bump_config_and_env_parsing(monkeypatch):
    cfg_empty = types.SimpleNamespace(additional_config={})
    monkeypatch.delenv("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP", raising=False)
    assert pbp.no_bucket_bump_from_config(cfg_empty) is False

    monkeypatch.setenv("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP", "1")
    assert pbp.no_bucket_bump_from_config(cfg_empty) is True

    cfg_off = types.SimpleNamespace(additional_config={"kv_rank_no_bucket_bump": False})
    assert pbp.no_bucket_bump_from_config(cfg_off) is False

    monkeypatch.setenv("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP", "bogus")
    with pytest.raises(ValueError):
        pbp.no_bucket_bump_from_config(cfg_empty)


def test_stage3_overlap_drain_stride_lockstep_and_immediate_triggers(monkeypatch):
    """Verify VLLM_TPU_STAGE3_DRAIN_STRIDE skips intermediate forward pumps,
    still fires immediately on queue growth or finished_req_ids, and leaves
    stride=1 behavior untouched."""
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    monkeypatch.setattr(tc.dist_utils, "get_stage3_overlap_load_drain_enabled", lambda: True)

    worker = object.__new__(tc.TPURaidenConnectorWorker)
    worker.is_producer = False
    worker._stage3_packed = None
    worker._stage3_tp_submits = []
    worker._stage3_owned_chunk_queue = [object()]
    worker._stage3_pull_park_exempt = False
    worker._stage3_pending_submits = {}
    worker._stage3_drain_stride = 4
    worker._stage3_drain_step_counter = 0
    worker._stage3_owned_queue_grew_this_step = False
    worker._stage3_owned_pumped_this_step = False

    pump_steps: list[int] = []
    worker._pump_stage3_owned_chunks = lambda: pump_steps.append(
        worker._stage3_drain_step_counter - 1
    )

    # 8 steady-state forward steps: pumps ONLY on steps 0 and 4 (75% skipped!)
    for _ in range(8):
        worker.overlap_stage3_load_drain(set())
        assert worker._stage3_owned_pumped_this_step is True
    assert pump_steps == [0, 4]

    # Step 8 (0 mod 4) -> pump; Step 9 with queue growth -> immediate pump!
    pump_steps.clear()
    worker.overlap_stage3_load_drain(set())  # step 8 -> fires
    worker._stage3_owned_queue_grew_this_step = True
    worker.overlap_stage3_load_drain(set())  # step 9 -> fires immediately (grew)
    assert worker._stage3_owned_queue_grew_this_step is False
    worker.overlap_stage3_load_drain(set())  # step 10 -> skipped
    worker.overlap_stage3_load_drain({"req-done"})  # step 11 -> fires immediately (finished)
    assert pump_steps == [8, 9, 11]

    # Negative control: stride=1 pumps every single step
    pump_steps.clear()
    worker._stage3_drain_stride = 1
    for _ in range(4):
        worker.overlap_stage3_load_drain(set())
    assert len(pump_steps) == 4
