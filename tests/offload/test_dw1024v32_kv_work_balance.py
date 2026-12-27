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
"""Unit tests for dw1024v32: DP=8 KV-work-balanced partition routing
(`kv_rank_balance_kv_slack` / `VLLM_TPU_KV_RANK_BALANCE_KV_SLACK`) eliminating
inter-rank attention+indexer skew waiting inside `tp_row_ag_rh_pair`."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.core import partitioned_block_pool as pbp
from vllm_torchtpu.runner import utils as runner_utils


def _req(req_id: str, num_tokens: int):
    return SimpleNamespace(request_id=req_id, num_tokens=num_tokens)


def test_balance_kv_slack_config_and_env_parsing(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_RANK_BALANCE_KV_SLACK", raising=False)
    cfg_empty = SimpleNamespace(additional_config={})
    assert pbp.balance_kv_slack_from_config(cfg_empty) == 0

    monkeypatch.setenv("VLLM_TPU_KV_RANK_BALANCE_KV_SLACK", "2")
    assert pbp.balance_kv_slack_from_config(cfg_empty) == 2

    cfg_override = SimpleNamespace(additional_config={"kv_rank_balance_kv_slack": 1})
    assert pbp.balance_kv_slack_from_config(cfg_override) == 1

    with pytest.raises(ValueError):
        pbp.balance_kv_slack_from_config(
            SimpleNamespace(additional_config={"kv_rank_balance_kv_slack": -1})
        )
    assert "kv_rank_balance_kv_slack" in runner_utils.HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_active_tokens_accounting_assign_and_release():
    pool = pbp.PartitionedBlockPool(
        num_gpu_blocks=64,
        enable_caching=False,
        hash_block_size=128,
        partitions=4,
        round_robin_tiebreak=True,
        balance_kv_slack=2,
    )
    p0 = pool.assign("r1", _req("r1", 80_000))
    assert pool.active_tokens[p0] == 80_000
    assert pool.requests[p0] == 1
    # Duplicate assign is idempotent
    assert pool.assign("r1", _req("r1", 80_000)) == p0
    assert pool.active_tokens[p0] == 80_000
    assert pool.requests[p0] == 1

    pool.release("r1")
    assert pool.active_tokens[p0] == 0
    assert pool.requests[p0] == 0
    # Releasing unknown / already-released request is safe
    pool.release("r1")
    pool.release("never_existed")
    assert sum(pool.active_tokens) == 0


def test_minimax_routes_long_prompt_to_light_partition_and_short_without_bucket_bloat():
    # Setup 2 partitions:
    #   p0: 4 reqs x 100k tokens = 400k active tokens (work = 416,384)
    #   p1: 5 reqs x  10k tokens =  50k active tokens (work =  70,480)
    pool = pbp.PartitionedBlockPool(
        num_gpu_blocks=256,
        enable_caching=False,
        hash_block_size=128,
        partitions=2,
        round_robin_tiebreak=True,
        balance_kv_slack=2,
    )
    for i in range(4):
        pool.owner[f"heavy_{i}"] = 0
        pool._owner_tokens[f"heavy_{i}"] = 100_000
    pool.requests[0] = 4
    pool.active_tokens[0] = 400_000
    for i in range(5):
        pool.owner[f"light_{i}"] = 1
        pool._owner_tokens[f"light_{i}"] = 10_000
    pool.requests[1] = 5
    pool.active_tokens[1] = 50_000

    # Long 80k request: placing on p0 pushes max_work to 500.5k vs keeping 416.4k on p1 (+1 max_req = +30k < +84k) -> picks p1!
    p_long = pool._least_loaded(_req("long_new", 80_000))
    assert p_long == 1

    # Short 4k request: placing on p0 adds only +8.1k max_work vs raising max_reqs 5->6 (+30k penalty) on p1 -> picks p0!
    p_short = pool._least_loaded(_req("short_new", 4_000))
    assert p_short == 0

    # Hard slack cap: if p1 already has lo_req + slack + 1 = 7 reqs, even a long request MUST go to p0!
    pool.requests[1] = 7
    assert pool._least_loaded(_req("long_capped", 80_000)) == 0


def test_respects_full_and_drain_and_legacy_zero_slack():
    # Legacy slack=0 preserves strict min-requests routing
    pool_legacy = pbp.PartitionedBlockPool(
        num_gpu_blocks=256,
        enable_caching=False,
        hash_block_size=128,
        partitions=2,
        round_robin_tiebreak=True,
        balance_kv_slack=0,
    )
    pool_legacy.requests = [4, 5]
    pool_legacy.active_tokens = [400_000, 10_000]
    assert pool_legacy._least_loaded(_req("long_legacy", 100_000)) == 0

    # With slack=2, drain-reserved partition is still avoided
    pool = pbp.PartitionedBlockPool(
        num_gpu_blocks=256,
        enable_caching=False,
        hash_block_size=128,
        partitions=2,
        round_robin_tiebreak=True,
        balance_kv_slack=2,
    )
    pool.requests = [4, 5]
    pool.active_tokens = [400_000, 10_000]
    pool._drain_reserved[1] = "other_big_req"
    assert pool._least_loaded(_req("long_blocked", 100_000)) == 0
