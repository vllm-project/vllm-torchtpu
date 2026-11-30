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
"""The arrival switches (``core.engine_arrivals``): off unless set, decode and
aggregate engine cores only, and the input thread's block hashes unchanged."""

import importlib
import random
import sys
import threading
import time

import pytest
from vllm import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request

from vllm_torchtpu.core import engine_arrivals
from vllm_torchtpu.megakernel import backend

BLOCK = 512


@pytest.fixture
def restore(monkeypatch):
    for name in ("hash_block_tokens", "NONE_HASH", "_NONE_HASH_SEED"):
        value = getattr(kv_cache_utils, name, None)
        monkeypatch.setattr(kv_cache_utils, name, value, raising=False)
    interval = sys.getswitchinterval()
    yield
    sys.setswitchinterval(interval)


def _request(i, blocks):
    rng = random.Random(i)
    return EngineCoreRequest(
        request_id=f"r{i}",
        prompt_token_ids=[rng.randrange(163_840) for _ in range(blocks * BLOCK + 7)],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _hasher(algo):
    fn = get_hash_fn_by_name(algo)
    kv_cache_utils.init_none_hash(fn)
    return kv_cache_utils.get_request_block_hasher(BLOCK, fn)


def _hashes(requests, hasher):
    return [Request.from_engine_core_request(r, hasher).block_hashes for r in requests]


def _on_thread(fn):
    out = []
    worker = threading.Thread(target=lambda: out.append(fn()))
    worker.start()
    worker.join()
    return out[0]


@pytest.mark.parametrize(
    ("value", "count"),
    [(None, 0), ("", 0), ("0", 0), ("x", 0), ("-3", 0), ("200", 200)],
)
def test_the_switches_read_their_env(monkeypatch, value, count):
    for name in ("K3_ENGINE_SWITCH_INTERVAL_US", "K3_PREPROCESS_YIELD_BLOCKS"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    try:
        module = importlib.reload(engine_arrivals)
        assert count == module.SWITCH_INTERVAL_US
        assert count == module.YIELD_BLOCKS
    finally:
        monkeypatch.delenv("K3_ENGINE_SWITCH_INTERVAL_US", raising=False)
        monkeypatch.delenv("K3_PREPROCESS_YIELD_BLOCKS", raising=False)
        importlib.reload(engine_arrivals)


def test_off_nothing_is_patched(monkeypatch, restore):
    from vllm.v1.engine.core import EngineCore

    monkeypatch.setattr(engine_arrivals, "SWITCH_INTERVAL_US", 0)
    monkeypatch.setattr(engine_arrivals, "YIELD_BLOCKS", 0)
    init, hasher = EngineCore.__init__, kv_cache_utils.hash_block_tokens
    interval = sys.getswitchinterval()
    monkeypatch.setattr(backend, "role", lambda config: "decode")
    engine_arrivals.install()
    engine_arrivals.apply(None)
    assert EngineCore.__init__ is init
    assert kv_cache_utils.hash_block_tokens is hasher
    assert sys.getswitchinterval() == interval


def test_the_engine_core_patch_wraps_construction(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    calls = []

    def original(self, vllm_config, *args, **kwargs):
        calls.append(vllm_config)

    monkeypatch.setattr(EngineCore, "__init__", original)
    monkeypatch.setattr(engine_arrivals, "YIELD_BLOCKS", 64)
    monkeypatch.setattr(
        engine_arrivals, "apply", lambda config: calls.append(("applied", config))
    )
    engine_arrivals.install()
    patched = EngineCore.__init__
    assert patched is not original and patched._k3_arrivals_patch
    engine_arrivals.install()
    assert EngineCore.__init__ is patched
    EngineCore.__init__(object.__new__(EngineCore), "config")
    assert calls == ["config", ("applied", "config")]


@pytest.mark.parametrize(
    ("role", "applied"),
    [("decode", True), ("aggregate", True), ("prefill", False), (None, False)],
)
def test_only_decode_and_aggregate_cores_apply(monkeypatch, restore, role, applied):
    monkeypatch.setattr(engine_arrivals, "SWITCH_INTERVAL_US", 200)
    monkeypatch.setattr(engine_arrivals, "YIELD_BLOCKS", 16)
    sys.setswitchinterval(0.005)
    monkeypatch.setattr(backend, "role", lambda config: role)
    hasher = kv_cache_utils.hash_block_tokens
    engine_arrivals.apply(None)
    assert round(sys.getswitchinterval() * 1e6) == (200 if applied else 5000)
    assert (kv_cache_utils.hash_block_tokens is not hasher) is applied
    if applied:
        assert kv_cache_utils.hash_block_tokens._k3_yield_every == 16
        assert kv_cache_utils.hash_block_tokens.__wrapped__ is hasher


@pytest.mark.parametrize("algo", ["sha256", "xxhash"])
def test_the_input_thread_hashes_are_unchanged(monkeypatch, restore, algo):
    if algo == "xxhash":
        pytest.importorskip("xxhash")
    requests = [_request(i, blocks) for i, blocks in enumerate((0, 1, 5, 23))]
    hasher = _hasher(algo)
    reference = _hashes(requests, hasher)
    sleeps = []
    sleep = time.sleep

    def record(seconds):
        sleeps.append(seconds)
        sleep(0)

    monkeypatch.setattr(engine_arrivals.time, "sleep", record)
    engine_arrivals.yield_between_block_hashes(4)
    assert _hashes(requests, hasher) == reference
    assert sleeps == []
    assert _on_thread(lambda: _hashes(requests, hasher)) == reference
    assert sleeps == [engine_arrivals.YIELD_S] * ((0 + 1 + 5 + 23) // 4)


def test_the_yield_installs_once(restore):
    engine_arrivals.yield_between_block_hashes(8)
    first = kv_cache_utils.hash_block_tokens
    engine_arrivals.yield_between_block_hashes(64)
    assert kv_cache_utils.hash_block_tokens is first
    assert first._k3_yield_every == 8


def test_the_patch_is_registered_where_engine_cores_start():
    from vllm_torchtpu import patch_registry

    stages = [
        p.stages for p in patch_registry.PATCHES if ".engine_arrivals:" in p.target
    ]
    assert stages == [("platform_activation", "worker_init", "engine_core")]
