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
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.engine import core_client

from vllm_torchtpu import patch_registry
from vllm_torchtpu.core import dp_cache_aware_routing
from vllm_torchtpu.core.dp_cache_aware_routing import (
    _PATCH_MARKER,
    _ROUTER_ATTR,
    CacheAwareDPRouter,
    _get_block_hashes,
    patch_dplb_cache_aware_routing,
)

_PATCHED_METHODS = (
    "__init__",
    "get_core_engine_for_request",
    "process_engine_outputs",
    "abort_requests_async",
    "reset_prefix_cache_async",
    "pause_generation_async",
    "sleep_async",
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
            prefix_caching_hash_algo="sha256",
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
    block_hashes: list[bytes] | None = None,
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
        block_hashes=block_hashes,
    )


def _restore_dplb_attrs(saved: dict[str, object]) -> None:
    cls = core_client.DPLBAsyncMPClient
    for name, val in saved.items():
        if val is not None:
            setattr(cls, name, val)
        elif name in cls.__dict__:
            delattr(cls, name)


@pytest.fixture(autouse=True)
def _apply_patch(monkeypatch: pytest.MonkeyPatch):
    cls = core_client.DPLBAsyncMPClient
    saved = {
        name: cls.__dict__.get(name) for name in (*_PATCHED_METHODS, _PATCH_MARKER)
    }
    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "1")
    patch_dplb_cache_aware_routing()
    try:
        yield
    finally:
        _restore_dplb_attrs(saved)


def test_patch_registered():
    targets = {p.target: p.stages for p in patch_registry.PATCHES}
    target = "vllm_torchtpu.core.dp_cache_aware_routing:patch_dplb_cache_aware_routing"
    assert target in targets
    assert "platform_activation" in targets[target]


def test_unpatched_when_env_disabled(monkeypatch: pytest.MonkeyPatch):
    cls = core_client.DPLBAsyncMPClient
    # Restore unpatched state within this test before checking opt-out.
    for name in (*_PATCHED_METHODS, _PATCH_MARKER):
        if name in cls.__dict__ and getattr(cls.__dict__[name], "__wrapped__", None):
            delattr(cls, name)
    if _PATCH_MARKER in cls.__dict__:
        delattr(cls, _PATCH_MARKER)
    orig_get = cls.get_core_engine_for_request
    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "0")
    patch_dplb_cache_aware_routing()
    assert not cls.__dict__.get(_PATCH_MARKER, False)
    assert cls.get_core_engine_for_request is orig_get


def test_multi_turn_prefix_affinity():
    client = _make_fake_client(dp_size=4, block_size=16)

    prompt_a1 = list(range(1, 65))
    eng_a1 = client.get_core_engine_for_request(_make_request("a-1", prompt_a1))
    assert eng_a1 == b"engine-0"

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

    prompt_b1 = list(range(1000, 1064))
    eng_b1 = client.get_core_engine_for_request(_make_request("b-1", prompt_b1))
    assert eng_b1 == b"engine-1"

    prompt_a2 = prompt_a1 + list(range(200, 216))
    eng_a2 = client.get_core_engine_for_request(_make_request("a-2", prompt_a2))
    assert eng_a2 == b"engine-0"


def test_load_vs_affinity_tradeoff():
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
    client.lb_engines[0] = [0, 0, 0.1]

    client.get_core_engine_for_request(
        _make_request("small-busy", list(range(500, 532)), data_parallel_rank=0)
    )
    followup = prefix + list(range(700, 716))
    assert (
        client.get_core_engine_for_request(_make_request("fu-1", followup))
        == b"engine-0"
    )

    client.get_core_engine_for_request(
        _make_request("huge-busy", list(range(2000, 2256)), data_parallel_rank=0)
    )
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

    client.lb_engines[0] = [2, 8, 0.95]
    client.lb_engines[1] = [0, 2, 0.20]
    followup = prefix + list(range(900, 916))
    assert (
        client.get_core_engine_for_request(_make_request("fu", followup)) == b"engine-1"
    )


def test_explicit_dp_rank_honored_and_recorded():
    client = _make_fake_client(dp_size=4, block_size=16)
    prefix = np.arange(64, dtype=np.int32)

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

    followup = np.concatenate([prefix, np.arange(200, 216, dtype=np.int32)])
    assert (
        client.get_core_engine_for_request(_make_request("unpinned-2", followup))
        == b"engine-3"
    )


def test_reset_prefix_cache_variants():
    client = _make_fake_client(dp_size=2, block_size=16)
    prefix = list(range(64))
    client.get_core_engine_for_request(_make_request("r1", prefix))
    router: CacheAwareDPRouter = client.__dict__[_ROUTER_ATTR]
    assert len(router.rank_caches[0]) == 4
    assert router.pending_prefill_tokens[0] == 64

    # Failed reset leaves index untouched.
    client.call_utility_all_async = AsyncMock(return_value=[True, False])
    assert asyncio.run(client.reset_prefix_cache_async()) is False
    assert len(router.rank_caches[0]) == 4
    assert router.pending_prefill_tokens[0] == 64

    # Successful reset without reset_running_requests keeps pending prefills.
    client.call_utility_all_async = AsyncMock(return_value=[True, True])
    assert asyncio.run(client.reset_prefix_cache_async()) is True
    assert all(len(c) == 0 for c in router.rank_caches)
    assert router.pending_prefill_tokens[0] == 64

    # Successful reset with reset_running_requests clears pending prefills too.
    client.get_core_engine_for_request(_make_request("r2", prefix))
    assert (
        asyncio.run(client.reset_prefix_cache_async(reset_running_requests=True))
        is True
    )
    assert all(len(c) == 0 for c in router.rank_caches)
    assert router.pending_prefill_tokens == [0, 0]


def test_pause_resume_and_sleep():
    client = _make_fake_client(dp_size=2, block_size=16)
    prefix = list(range(64))
    client.get_core_engine_for_request(_make_request("r1", prefix))
    router: CacheAwareDPRouter = client.__dict__[_ROUTER_ATTR]
    assert len(router.rank_caches[0]) == 4
    assert router.pending_prefill_tokens[0] == 64

    # keep + clear_cache=False preserves both prefix index and pending prefills.
    asyncio.run(client.pause_generation_async(mode="keep", clear_cache=False))
    assert len(router.rank_caches[0]) == 4
    assert router.pending_prefill_tokens[0] == 64

    # abort + clear_cache=False preserves prefix index, clears pending prefills.
    asyncio.run(client.pause_generation_async(mode="abort", clear_cache=False))
    assert len(router.rank_caches[0]) == 4
    assert router.pending_prefill_tokens == [0, 0]

    # abort + clear_cache=True clears both.
    client.get_core_engine_for_request(_make_request("r1b", prefix))
    asyncio.run(client.pause_generation_async(mode="abort", clear_cache=True))
    assert all(len(c) == 0 for c in router.rank_caches)
    assert router.pending_prefill_tokens == [0, 0]

    # sleep_async also clears prefix index and aborted pending prefills.
    client.get_core_engine_for_request(_make_request("r2", prefix))
    assert len(router.rank_caches[0]) > 0 or len(router.rank_caches[1]) > 0
    asyncio.run(client.sleep_async(level=1, mode="abort"))
    assert all(len(c) == 0 for c in router.rank_caches)
    assert router.pending_prefill_tokens == [0, 0]


def test_in_flight_empty_tokens_and_prebuilt_block_hashes():
    client = _make_fake_client(dp_size=2, block_size=16)
    # Streaming-input request already in flight returns its existing engine.
    client.reqs_in_flight["stream-1"] = b"engine-1"
    assert (
        client.get_core_engine_for_request(
            _make_request("stream-1", list(range(64)), resumable=True)
        )
        == b"engine-1"
    )

    # Empty / None prompt_token_ids delegates to upstream cleanly.
    assert client.get_core_engine_for_request(_make_request("empty", [])) == b"engine-0"
    assert (
        client.get_core_engine_for_request(_make_request("none", None)) == b"engine-1"
    )

    # Pre-populated request.block_hashes is used directly.
    prebuilt = [b"blk-0", b"blk-1"]
    hash_fn = get_hash_fn_by_name("sha256")
    assert (
        _get_block_hashes(
            _make_request("pre", list(range(32)), block_hashes=prebuilt), 16, hash_fn
        )
        == prebuilt
    )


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
    # Tail block evicted first; the chain head survives.
    assert list(router.rank_caches[0].keys()) == [b"30", b"20", b"10"]
    assert router.probe_cached_tokens(0, [b"10", b"20", b"30", b"40"]) == 48
    router.record_dispatch(0, "r2", [b"20", b"50"], 32)
    assert list(router.rank_caches[0].keys()) == [b"10", b"50", b"20"]


def test_lru_eviction_keeps_chain_heads():
    hash_fn = get_hash_fn_by_name("sha256")
    router = CacheAwareDPRouter(
        num_engines=1, block_size=16, hash_fn=hash_fn, max_blocks_per_rank=6
    )
    chain_a = [b"a0", b"a1", b"a2", b"a3"]
    chain_b = [b"b0", b"b1", b"b2", b"b3"]
    router.record_dispatch(0, "a", chain_a, 64)
    router.record_dispatch(0, "b", chain_b, 64)
    # Over capacity by two: evicts chain A's tail, so its prefix still matches.
    assert router.probe_cached_tokens(0, chain_a) == 32
    assert router.probe_cached_tokens(0, chain_b) == 64


def test_imbalance_guard_overrides_prefix_affinity():
    client = _make_fake_client(dp_size=2, block_size=16)

    shared_prefix = list(range(512))
    assert (
        client.get_core_engine_for_request(_make_request("seed", shared_prefix))
        == b"engine-0"
    )
    asyncio.run(
        client.process_engine_outputs(
            client,
            SimpleNamespace(
                outputs=[SimpleNamespace(request_id="seed")],
                finished_requests=None,
            ),
        )
    )

    question = shared_prefix + list(range(9000, 9016))
    # Warm rank is busy decoding, but within the imbalance threshold: affinity
    # still wins.
    client.lb_engines[0] = [0, 30, 0.1]
    client.lb_engines[1] = [0, 0, 0.0]
    assert (
        client.get_core_engine_for_request(_make_request("q-1", question))
        == b"engine-0"
    )

    # Decode load on the warm rank exceeds both thresholds: route to the idle
    # rank even though it has no cached prefix.
    client.lb_engines[0] = [0, 40, 0.1]
    client.lb_engines[1] = [0, 0, 0.0]
    assert (
        client.get_core_engine_for_request(_make_request("q-2", question))
        == b"engine-1"
    )
    router: CacheAwareDPRouter = client.__dict__[_ROUTER_ATTR]
    assert (
        router.probe_cached_tokens(
            1,
            _get_block_hashes(
                _make_request("q-3", question), router.block_size, router.hash_fn
            ),
        )
        == 528
    )


def test_disabled_via_env_or_prefix_caching_off(monkeypatch: pytest.MonkeyPatch):
    c_off = _make_fake_client(dp_size=2, block_size=16, enable_prefix_caching=False)
    prefix = list(range(64))
    with patch.object(dp_cache_aware_routing.logger, "warning_once") as warn_mock:
        assert (
            c_off.get_core_engine_for_request(_make_request("r1", prefix))
            == b"engine-0"
        )
        warn_mock.assert_called_once()
        assert "enable_prefix_caching=False" in warn_mock.call_args[0][0]
    assert _ROUTER_ATTR not in c_off.__dict__

    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "0")
    c_env = _make_fake_client(dp_size=2, block_size=16, enable_prefix_caching=True)
    assert c_env.get_core_engine_for_request(_make_request("r1", prefix)) == b"engine-0"
    assert _ROUTER_ATTR not in c_env.__dict__


def test_raises_when_multiple_api_servers(monkeypatch: pytest.MonkeyPatch):
    client = _make_fake_client(dp_size=4, block_size=16, client_count=4)
    prefix = list(range(64))
    with pytest.raises(ValueError, match="client_count=4"):
        client.get_core_engine_for_request(_make_request("r1", prefix))

    # Patched __init__ also fails fast on client_count > 1.
    def _fake_super_init(self, vllm_config, *args, **kwargs):
        self.vllm_config = vllm_config
        self.core_engines = [b"e0", b"e1"]
        self.lb_engines = [[0, 0, 0.0], [0, 0, 0.0]]
        self.client_index = 0

    with patch.object(core_client.DPAsyncMPClient, "__init__", _fake_super_init):
        vllm_cfg = SimpleNamespace(
            cache_config=SimpleNamespace(
                enable_prefix_caching=True,
                block_size=16,
                prefix_caching_hash_algo="sha256",
            )
        )
        with pytest.raises(ValueError, match="client_count=4"):
            core_client.DPLBAsyncMPClient(vllm_cfg, None, False, client_count=4)

    monkeypatch.setenv("TPU_DP_CACHE_AWARE_ROUTING", "0")
    assert (
        client.get_core_engine_for_request(_make_request("r1", prefix)) == b"engine-0"
    )
