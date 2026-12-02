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
"""Unit tests for cache-aware DP routing on DPLBAsyncMPClient."""

import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.engine import core_client

from vllm_torchtpu import patch_registry
from vllm_torchtpu.core.dp_cache_aware_routing import (
    _ROUTER_ATTR,
    CacheAwareDPRouter,
    _get_block_hashes,
    patch_dplb_cache_aware_routing,
)


def _make_fake_client(
    dp_size: int = 4,
    block_size: int = 16,
    enable_prefix_caching: bool = True,
    client_count: int = 1,
) -> core_client.DPLBAsyncMPClient:
    """Create a lightweight DPLBAsyncMPClient without spawning ZMQ/EngineCore."""
    client = object.__new__(core_client.DPLBAsyncMPClient)
    client.client_count = client_count
    client.client_index = 0
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.core_engines = [f"engine-{i}".encode() for i in range(dp_size)]
    client.lb_engines = [[0, 0, 0.0] for _ in range(dp_size)]
    client.eng_start_index = 0
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            block_size=block_size,
        )
    )
    client.resources = SimpleNamespace(engine_dead=False)
    client._send_input = AsyncMock()
    client.call_utility_all_async = AsyncMock(return_value=[True] * dp_size)
    return client


def _make_request(
    req_id: str,
    tokens: list[int] | np.ndarray | None,
    *,
    data_parallel_rank: int | None = None,
    cache_salt: str | None = None,
    lora_int_id: int | None = None,
    resumable: bool = False,
) -> SimpleNamespace:
    lora_req = (
        SimpleNamespace(lora_int_id=lora_int_id) if lora_int_id is not None else None
    )
    return SimpleNamespace(
        request_id=req_id,
        prompt_token_ids=tokens,
        data_parallel_rank=data_parallel_rank,
        pooling_params=None,
        cache_salt=cache_salt,
        lora_request=lora_req,
        resumable=resumable,
    )


@pytest.fixture(autouse=True)
def _apply_patch(monkeypatch):
    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "1")
    patch_dplb_cache_aware_routing()


def test_patch_registered_in_registry():
    targets = {p.target: p.stages for p in patch_registry.PATCHES}
    target = "vllm_torchtpu.core.dp_cache_aware_routing:patch_dplb_cache_aware_routing"
    assert target in targets
    assert "platform_activation" in targets[target]


def test_multi_turn_prefix_affinity():
    client = _make_fake_client(dp_size=4, block_size=16)

    # Turn 1 of conversation A lands on engine-0.
    prompt_a1 = list(range(1, 65))  # 4 full blocks (64 tokens)
    eng_a1 = client.get_core_engine_for_request(_make_request("a-1", prompt_a1))
    assert eng_a1 == b"engine-0"

    # Simulate turn 1 prefill finishing (first token emitted).
    asyncio.run(
        client.process_engine_outputs(
            client,
            SimpleNamespace(
                outputs=[SimpleNamespace(request_id="a-1")],
                finished_requests={"a-1"},
            ),
        )
    )
    client.lb_engines[0] = [0, 0, 0.1]

    # Turn 1 of conversation B (unrelated) should spread to engine-1 via
    # rotating eng_start_index.
    prompt_b1 = list(range(1000, 1064))
    eng_b1 = client.get_core_engine_for_request(_make_request("b-1", prompt_b1))
    assert eng_b1 == b"engine-1"

    # Turn 2 of conversation A extends prompt_a1 by 16 tokens -> must return
    # to engine-0 despite eng_start_index having rotated to 2.
    prompt_a2 = prompt_a1 + list(range(200, 216))
    eng_a2 = client.get_core_engine_for_request(_make_request("a-2", prompt_a2))
    assert eng_a2 == b"engine-0"


def test_load_vs_affinity_tradeoff():
    client = _make_fake_client(dp_size=2, block_size=16)

    # Seed engine-0 with a 64-token prefix, then complete its prefill.
    prefix = list(range(64))
    assert (
        client.get_core_engine_for_request(_make_request("seed", prefix)) == b"engine-0"
    )
    asyncio.run(
        client.process_engine_outputs(
            client,
            SimpleNamespace(
                outputs=[SimpleNamespace(request_id="seed")],
                finished_requests={"seed"},
            ),
        )
    )
    client.lb_engines[0] = [0, 0, 0.1]

    # Put 32 pending prefill tokens on engine-0 via an unrelated request pinned
    # to rank 0.
    client.get_core_engine_for_request(
        _make_request("small-busy", list(range(500, 532)), data_parallel_rank=0)
    )
    # Follow-up request has 80 tokens (64 cached on rank 0 -> 16 uncached).
    # Rank 0 load: 32 + 16 = 48. Rank 1 load: 0 + 80 = 80 -> stays on rank 0.
    followup = prefix + list(range(700, 716))
    assert (
        client.get_core_engine_for_request(_make_request("fu-1", followup))
        == b"engine-0"
    )

    # Now load rank 0 with a huge 256-token pending prefill.
    client.get_core_engine_for_request(
        _make_request("huge-busy", list(range(2000, 2256)), data_parallel_rank=0)
    )
    # Another follow-up with the same prefix:
    # Rank 0 load: (32 + 16 + 256) + 16 = 320. Rank 1 load: 0 + 80 = 80
    # -> spills over to rank 1!
    assert (
        client.get_core_engine_for_request(_make_request("fu-2", followup))
        == b"engine-1"
    )


def test_pending_prefill_released_on_first_token_and_abort():
    client = _make_fake_client(dp_size=2, block_size=16)

    client.get_core_engine_for_request(_make_request("r1", list(range(64))))
    client.get_core_engine_for_request(_make_request("r2", list(range(100, 164))))
    router: CacheAwareDPRouter = client.__dict__[_ROUTER_ATTR]
    assert router.pending_prefill_tokens == [64, 64]

    # First token emitted for r1 (not finished yet) -> prefill released!
    asyncio.run(
        client.process_engine_outputs(
            client,
            SimpleNamespace(
                outputs=[SimpleNamespace(request_id="r1")],
                finished_requests=None,
            ),
        )
    )
    assert router.pending_prefill_tokens == [0, 64]

    # Abort r2 -> prefill released!
    asyncio.run(client.abort_requests_async(["r2"]))
    assert router.pending_prefill_tokens == [0, 0]


def test_kv_pressure_penalty_spills_over():
    client = _make_fake_client(dp_size=2, block_size=16)

    prefix = list(range(64))
    assert (
        client.get_core_engine_for_request(_make_request("seed", prefix)) == b"engine-0"
    )
    asyncio.run(
        client.process_engine_outputs(
            client,
            SimpleNamespace(
                outputs=[SimpleNamespace(request_id="seed")],
                finished_requests={"seed"},
            ),
        )
    )

    # Rank 0 is queuing (waiting=2) at 95% KV usage -> penalty pushes follow-up
    # to rank 1 instead of thrashing rank 0's cache.
    client.lb_engines[0] = [2, 8, 0.95]
    client.lb_engines[1] = [0, 2, 0.20]
    followup = prefix + list(range(900, 916))
    assert (
        client.get_core_engine_for_request(_make_request("fu", followup)) == b"engine-1"
    )


def test_explicit_dp_rank_honored_and_recorded():
    client = _make_fake_client(dp_size=4, block_size=16)
    prefix = np.arange(64, dtype=np.int32)

    # Explicitly pin turn 1 to rank 3.
    eng = client.get_core_engine_for_request(
        _make_request("pinned-1", prefix, data_parallel_rank=3)
    )
    assert eng == b"engine-3"
    asyncio.run(
        client.process_engine_outputs(
            client,
            SimpleNamespace(
                outputs=[SimpleNamespace(request_id="pinned-1")],
                finished_requests={"pinned-1"},
            ),
        )
    )
    client.lb_engines[3] = [0, 0, 0.1]

    # Unpinned turn 2 should discover the prefix on rank 3.
    followup = np.concatenate([prefix, np.arange(200, 216, dtype=np.int32)])
    assert (
        client.get_core_engine_for_request(_make_request("unpinned-2", followup))
        == b"engine-3"
    )


def test_reset_prefix_cache_clears_index():
    client = _make_fake_client(dp_size=2, block_size=16)
    prefix = list(range(64))
    client.get_core_engine_for_request(_make_request("r1", prefix))
    router: CacheAwareDPRouter = client.__dict__[_ROUTER_ATTR]
    assert len(router.rank_caches[0]) == 4

    ok = asyncio.run(client.reset_prefix_cache_async())
    assert ok is True
    assert all(len(c) == 0 for c in router.rank_caches)


def test_pause_resume_and_sleep():
    client = _make_fake_client(dp_size=2, block_size=16)
    prefix = list(range(64))
    client.get_core_engine_for_request(_make_request("r1", prefix))
    router: CacheAwareDPRouter = client.__dict__[_ROUTER_ATTR]
    assert len(router.rank_caches[0]) == 4
    assert router.pending_prefill_tokens[0] == 64

    # keep + clear_cache=False preserves both prefix index and pending prefills.
    if hasattr(client, "pause_generation_async"):
        asyncio.run(client.pause_generation_async(mode="keep", clear_cache=False))
        assert len(router.rank_caches[0]) == 4
        assert router.pending_prefill_tokens[0] == 64

        # abort + clear_cache=True clears both.
        asyncio.run(client.pause_generation_async(mode="abort", clear_cache=True))
        assert all(len(c) == 0 for c in router.rank_caches)
        assert router.pending_prefill_tokens == [0, 0]

    # sleep_async also clears prefix index and aborted pending prefills.
    client.get_core_engine_for_request(_make_request("r2", prefix))
    assert len(router.rank_caches[0]) > 0 or len(router.rank_caches[1]) > 0
    asyncio.run(client.sleep_async(level=1, mode="abort"))
    assert all(len(c) == 0 for c in router.rank_caches)
    assert router.pending_prefill_tokens == [0, 0]


def test_cache_salt_and_lora_isolation():
    hash_fn = get_hash_fn_by_name("sha256")
    tokens = list(range(64))
    h_base = _get_block_hashes(_make_request("r0", tokens), 16, hash_fn)
    h_numpy = _get_block_hashes(
        _make_request("r1", np.arange(64, dtype=np.int32)), 16, hash_fn
    )
    assert h_base == h_numpy
    h_salt = _get_block_hashes(
        _make_request("r2", tokens, cache_salt="tenant-a"), 16, hash_fn
    )
    h_lora = _get_block_hashes(_make_request("r3", tokens, lora_int_id=7), 16, hash_fn)
    assert h_base != h_salt
    assert h_base != h_lora
    assert h_salt != h_lora


def test_lru_eviction_bounds_memory():
    hash_fn = get_hash_fn_by_name("sha256")
    router = CacheAwareDPRouter(
        num_engines=1, block_size=16, hash_fn=hash_fn, max_blocks_per_rank=3
    )
    router.record_dispatch(0, "r1", [b"10", b"20", b"30", b"40"], 64)
    assert list(router.rank_caches[0].keys()) == [b"20", b"30", b"40"]
    # Accessing b"20" moves it to MRU; adding b"50" evicts b"30".
    router.record_dispatch(0, "r2", [b"20", b"50"], 32)
    assert list(router.rank_caches[0].keys()) == [b"40", b"20", b"50"]


def test_disabled_via_env_or_prefix_caching_off(monkeypatch):
    # Prefix caching off -> router not created, falls back to upstream.
    c_off = _make_fake_client(dp_size=2, block_size=16, enable_prefix_caching=False)
    prefix = list(range(64))
    assert c_off.get_core_engine_for_request(_make_request("r1", prefix)) == b"engine-0"
    assert _ROUTER_ATTR not in c_off.__dict__

    # Env var disabled -> falls back to upstream round-robin.
    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "0")
    c_env = _make_fake_client(dp_size=2, block_size=16, enable_prefix_caching=True)
    assert c_env.get_core_engine_for_request(_make_request("r1", prefix)) == b"engine-0"
    assert _ROUTER_ATTR not in c_env.__dict__


def test_raises_when_multiple_api_servers(monkeypatch):
    client = _make_fake_client(dp_size=4, block_size=16, client_count=4)
    prefix = list(range(64))
    with pytest.raises(ValueError, match="client_count=4"):
        client.get_core_engine_for_request(_make_request("r1", prefix))

    # Disabled -> multi-API-server works normally via upstream fallback.
    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "0")
    assert (
        client.get_core_engine_for_request(_make_request("r1", prefix)) == b"engine-0"
    )
