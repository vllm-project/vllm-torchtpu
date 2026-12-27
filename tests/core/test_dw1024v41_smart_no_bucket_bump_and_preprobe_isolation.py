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
"""Unit tests for dw1024v41:
1. Smart thresholded `no_bucket_bump_override_tokens` in PartitionedBlockPool:
   - Still blocks Turn-0 / small-hit bucket bumps (`rank_hit < override_tokens`).
   - Preserves large multi-turn HBM/DRAM prefix hits (`rank_hit >= best_non_bump + override_tokens`)
     within `lo + affinity_slack` so 100k-token trajectories are never evicted onto cold partitions.
   - Still respects hard `lo + affinity_slack` cap to prevent runaway partition skew.
2. Dedicated 1-thread `_stage3_preprobe_executor` and bounded `_stage3_shadow_pre_cancelled`
   pruning under continuous shadow load in TPURaidenConnectorWorker.
"""

from __future__ import annotations

import types
import pytest

from vllm_torchtpu.core import partitioned_block_pool as pbp
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc


def _make_pool(
    *,
    partitions: int = 8,
    blocks_per_part: int = 2000,
    affinity_slack: int = 3,
    no_bucket_bump: bool = True,
    no_bucket_bump_override_tokens: int = 16384,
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
        no_bucket_bump=no_bucket_bump,
        no_bucket_bump_override_tokens=no_bucket_bump_override_tokens,
    )
    pool.blocks_needed = lambda toks: max(1, (int(toks) + 127) // 128)
    return pool


def _req(req_id: str, num_tokens: int = 100_000):
    return types.SimpleNamespace(request_id=req_id, num_tokens=num_tokens)


def test_override_blocks_turn0_and_small_shared_prefix_magnetism():
    """Small shared system prompt (4k-12k < 16k override) must NOT bump hi."""
    pool = _make_pool(no_bucket_bump=True, no_bucket_bump_override_tokens=16384)
    pool.requests = [1, 0, 0, 0, 0, 0, 0, 0]
    pool.prefix_hit = lambda r: 12_000 if pool.current == 0 else 0
    owner, hit, _ = pool._choose(_req("r_small", num_tokens=20_000))
    assert owner != 0
    assert hit == 0


def test_override_preserves_large_multiturn_hbm_prefix_hit_on_hi_partition():
    """When 7/8 partitions are at hi=4 and p7 is at lo=3, a 96k-token hit on p2
    MUST stay on p2 instead of being forced onto cold p7 (0 hit)."""
    # Negative control: strict dw1024v39 (override=0) drops p2 and hits 0 on p7!
    strict_pool = _make_pool(no_bucket_bump=True, no_bucket_bump_override_tokens=0)
    strict_pool.requests = [4, 4, 4, 4, 4, 4, 4, 3]
    strict_pool.prefix_hit = lambda r: 96_000 if strict_pool.current == 2 else 0
    strict_owner, strict_hit, _ = strict_pool._choose(_req("r_long"))
    assert strict_owner == 7
    assert strict_hit == 0

    # New behavior: override=16384 keeps 96k hit on p2!
    smart_pool = _make_pool(no_bucket_bump=True, no_bucket_bump_override_tokens=16384)
    smart_pool.requests = [4, 4, 4, 4, 4, 4, 4, 3]
    smart_pool.prefix_hit = lambda r: 96_000 if smart_pool.current == 2 else 0
    owner, hit, _ = smart_pool._choose(_req("r_long"))
    assert owner == 2
    assert hit == 96_000


def test_override_requires_net_gain_above_best_non_bumping_partition():
    """If non-bumping p7 already has 64k and bumping p2 has 72k (net diff 8k < 16k),
    p7 wins so we do NOT bump the MoE token bucket for a tiny delta."""
    pool = _make_pool(no_bucket_bump=True, no_bucket_bump_override_tokens=16384)
    pool.requests = [4, 4, 4, 4, 4, 4, 4, 3]
    hits = {2: 72_000, 7: 64_000}
    pool.prefix_hit = lambda r: hits.get(pool.current, 0)
    owner, hit, _ = pool._choose(_req("r_close"))
    assert owner == 7
    assert hit == 64_000

    # If p2 leads by >= 16384 (84k vs 64k = +20k), p2 wins!
    hits[2] = 84_000
    owner2, hit2, _ = pool._choose(_req("r_worth"))
    assert owner2 == 2
    assert hit2 == 84_000


def test_override_counts_host_dram_tier_assign_hits():
    """Under kv_offload_tier_assign, a 96k host DRAM hit on a hi partition
    counts toward override_tokens so returning trajectories hit local DRAM."""
    pool = _make_pool(no_bucket_bump=True, no_bucket_bump_override_tokens=16384)
    pool.requests = [4, 4, 4, 4, 4, 4, 4, 3]
    pool.prefix_hit = lambda r: 0
    pool.host_prefix_hits_batch = lambda pairs, req: {
        i: (96_000 if i == 3 else 0) for i, _ in pairs
    }
    owner, hit, _ = pool._choose(_req("r_dram"))
    assert owner == 3
    assert hit == 0  # HBM hit is 0, routed for 96k host DRAM hit


def test_override_still_enforces_hard_affinity_slack_cap():
    """Even a 200k hit cannot violate `requests[i] > lo + affinity_slack`."""
    pool = _make_pool(
        affinity_slack=2,
        no_bucket_bump=True,
        no_bucket_bump_override_tokens=16384,
    )
    pool.requests = [6, 3, 3, 3, 3, 3, 3, 3]  # p0 has 6 > lo(3) + slack(2) = 5
    pool.prefix_hit = lambda r: 200_000 if pool.current == 0 else 0
    owner, _, _ = pool._choose(_req("r_skew", num_tokens=200_000))
    assert owner != 0


def test_override_config_and_env_parsing(monkeypatch):
    cfg_empty = types.SimpleNamespace(additional_config={})
    monkeypatch.delenv("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP_OVERRIDE_TOKENS", raising=False)
    assert pbp.no_bucket_bump_override_tokens_from_config(cfg_empty) == 0

    monkeypatch.setenv("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP_OVERRIDE_TOKENS", "16384")
    assert pbp.no_bucket_bump_override_tokens_from_config(cfg_empty) == 16384

    cfg_set = types.SimpleNamespace(
        additional_config={"kv_rank_no_bucket_bump_override_tokens": 8192}
    )
    assert pbp.no_bucket_bump_override_tokens_from_config(cfg_set) == 8192

    for bad in ("-1", "abc"):
        monkeypatch.setenv("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP_OVERRIDE_TOKENS", bad)
        with pytest.raises(ValueError):
            pbp.no_bucket_bump_override_tokens_from_config(cfg_empty)

    with pytest.raises(ValueError):
        pbp.no_bucket_bump_override_tokens_from_config(
            types.SimpleNamespace(
                additional_config={"kv_rank_no_bucket_bump_override_tokens": True}
            )
        )


def test_preprobe_uses_dedicated_executor_and_prunes_stale_cancelled_cache():
    """_drain_stage3_shadow_cancel_probe must submit on _stage3_preprobe_executor
    (isolated from _stage3_register_executor) and prune stale entries > 1024
    even while pending is continuously non-empty."""
    worker = object.__new__(tc.TPURaidenConnectorWorker)
    worker._stage3_shadow_pre_cancelled = {(f"stale-{i}", i) for i in range(1500)}
    worker._stage3_shadow_pre_cancelled.add(("active.c0.own-t", 42))
    worker._stage3_shadow_preprobe_job = None
    worker._stage3_shadow_preprobe_last_t = 0.0
    worker._stage3_shadow_preprobe_stats = [0, 0, 0, 1e18]
    worker._stage3_chunked_sends = {
        "active": types.SimpleNamespace(uuid=100, finished=True)
    }

    submitted_on = []

    class _FakeExec:
        def submit(self, fn):
            submitted_on.append("preprobe")
            res = fn()
            fut = types.SimpleNamespace(done=lambda: True, result=lambda: res)
            return fut

    worker._stage3_preprobe_executor = lambda: _FakeExec()
    worker._stage3_register_executor = lambda: (_ for _ in ()).throw(
        AssertionError("preprobe must NOT share _stage3_register_executor")
    )
    facade = types.SimpleNamespace(
        get_request_block_status=lambda keys: [
            tc._STAGE3_REGISTRY_STATUS_CANCELLED for _ in keys
        ]
    )
    worker._require_stage3_controller = lambda: (facade, None)
    worker._local_raiden_transfer_rank = lambda: 0

    chunk = types.SimpleNamespace(
        req_id="active",
        uuid=100,
        todo=[
            ("active.c0.own-t", 42, (), [], 16384),
            ("active.c0.own-d", 43, (), [], 16384),
        ],
    )
    worker._drain_stage3_shadow_cancel_probe([chunk])

    assert submitted_on == ["preprobe"]
    # Stale 1500 entries pruned, active cached key retained!
    assert len(worker._stage3_shadow_pre_cancelled) == 1
    assert ("active.c0.own-t", 42) in worker._stage3_shadow_pre_cancelled

    # Second call harvests the newly probed active.c0.own-d key!
    worker._drain_stage3_shadow_cancel_probe([chunk])
    assert ("active.c0.own-d", 43) in worker._stage3_shadow_pre_cancelled
    assert len(worker._stage3_shadow_pre_cancelled) == 2
