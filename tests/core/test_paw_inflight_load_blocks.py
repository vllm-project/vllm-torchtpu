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
"""Unit and real-scheduler tests for paw_max_inflight_load_blocks."""

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.test_prefix_aware_scheduler import _make_request, _make_scheduler
from vllm_torchtpu.core.prefill_spacing_scheduler import SyncPrefillSpacingScheduler
from vllm_torchtpu.core.prefix_aware_scheduler import (
    DEFAULT_PAW_MAX_INFLIGHT_LOAD_BLOCKS,
    _max_inflight_load_blocks_from_config,
)
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY,
)

BS = 16
T0 = 1_000_000.0
MODEL = "facebook/opt-125m"


@pytest.fixture(scope="module")
def sched_model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


class _FakeAsyncOffloadConnector(KVConnectorBase_V1):
    """Minimal async KV connector + ExternalPrefixProbe for Scheduler tests."""

    external_loads_are_async = True

    def __init__(
        self,
        ext_tokens: dict[str, int],
        *,
        none_ids: set[str] | None = None,
        delay_free: bool = False,
        group_ids: tuple[int, ...] = (0,),
    ):
        self.ext_tokens = ext_tokens
        self.none_ids = none_ids or set()
        self.delay_free = delay_free
        self.group_ids = group_ids
        self.started: list[str] = []

    def start_load_kv(self, forward_context, **kwargs):
        return None

    def wait_for_layer_load(self, layer_name):
        return None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return None

    def wait_for_save(self):
        return None

    def peek_external_prefix_tokens(self, request: Request, local: int) -> int:
        return max(self.ext_tokens.get(request.request_id, 0) - local, 0)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int):
        if request.request_id in self.none_ids:
            return None, False
        ext = max(self.ext_tokens.get(request.request_id, 0) - num_computed_tokens, 0)
        return ext, ext > 0

    def update_state_after_alloc(self, request: Request, blocks, num_external: int):
        if num_external > 0:
            self.started.append(request.request_id)

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        return self.group_ids

    def build_connector_meta(self, scheduler_output):
        return None

    def request_finished(self, request: Request, block_ids):
        return self.delay_free and bool(block_ids), None

    def request_finished_all_groups(self, request: Request, block_ids):
        return self.delay_free and any(block_ids), None


def _build_real_scheduler(
    model_config,
    monkeypatch,
    *,
    additional_config: dict | None = None,
    max_num_batched_tokens: int = 256,
    groups: list[KVCacheGroupSpec] | None = None,
    block_size: int = BS,
    hash_block_size: int | None = None,
):
    monkeypatch.setenv("VLLM_TPU_PREFILL_SRPT", "1")
    monkeypatch.setenv("VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S", "0")
    monkeypatch.setenv("VLLM_TPU_PREFILL_SPACING_FRAC", "0")
    num_blocks = 256
    if groups is None:
        groups = [
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ]
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=32,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=False,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config=additional_config or {},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    s = SyncPrefillSpacingScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=hash_block_size,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(hash_block_size or block_size, sha256)
    return s, hasher


def _make_real_req(
    rid: str,
    num_tokens: int,
    hasher,
    seed: int,
    *,
    prefix: list[int] | None = None,
) -> Request:
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    pref = list(prefix or ())
    tail_len = max(num_tokens - len(pref), 0)
    prompt = pref + [seed * 100_000 + i for i in range(tail_len)]
    r = Request(rid, prompt[:num_tokens], params, None, block_hasher=hasher)
    r.arrival_time = T0
    return r


def _attach_conn(s, conn):
    s.connector = conn
    s._paw_probe = conn
    s._sync_paw_probe_caps(conn)


def _preempted(req: Request) -> Request:
    req.num_preemptions = 1
    req.status = RequestStatus.PREEMPTED
    return req


def test_max_inflight_load_blocks_config_and_hash_ignored():
    assert PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert (
        _max_inflight_load_blocks_from_config(None)
        == DEFAULT_PAW_MAX_INFLIGHT_LOAD_BLOCKS
        == 0
    )
    assert (
        _max_inflight_load_blocks_from_config(
            SimpleNamespace(additional_config={PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY: 512})
        )
        == 512
    )
    assert (
        _max_inflight_load_blocks_from_config(
            SimpleNamespace(additional_config={PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY: "256"})
        )
        == 256
    )
    for bad in (-1, True, False, 1.5, "abc"):
        with pytest.raises(ValueError, match="paw_max_inflight_load_blocks"):
            _max_inflight_load_blocks_from_config(
                SimpleNamespace(
                    additional_config={PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY: bad}
                )
            )


def test_no_starvation_for_fitting_and_oversize_loads_across_steps(
    sched_model_config, monkeypatch
):
    """Both a large fitting load (8 blocks at cap 12) and an oversize load
    (20 blocks at cap 12) must admit within a few steps under a steady stream
    of shorter-cold 3-block arrivals."""
    for target_blocks in (8, 20):
        s, h = _build_real_scheduler(
            sched_model_config,
            monkeypatch,
            additional_config={"paw_max_inflight_load_blocks": 12},
        )
        ext = {"init": 9 * BS, "target": target_blocks * BS}
        conn = _FakeAsyncOffloadConnector(ext)
        _attach_conn(s, conn)

        s.add_request(_make_real_req("init", 9 * BS + 8, h, 1))
        s.schedule()
        assert conn.started == ["init"]

        s.add_request(_make_real_req("target", target_blocks * BS + 12, h, 2))
        s.schedule()
        assert "target" not in conn.started
        admitted_step = None
        for step in range(1, 10):
            rid = f"small_{step}"
            ext[rid] = 3 * BS
            s.add_request(_make_real_req(rid, 3 * BS + 4, h, 10 + step))
            if step == 3:
                s.finished_recving_kv_req_ids.add("init")
            s.schedule()
            if "target" in conn.started:
                admitted_step = step
                break
        assert admitted_step is not None and admitted_step <= 4


def test_small_load_backfills_ahead_of_latched_head(sched_model_config, monkeypatch):
    """A load sorted ahead of a latched head backfills when both fit within
    the block cap, while still holding loads that would starve the head."""
    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
        max_num_batched_tokens=64,
    )
    ext = {"inf": 8 * BS, "head": 6 * BS, "blocked": 5 * BS, "tiny": 2 * BS}
    conn = _FakeAsyncOffloadConnector(ext)
    _attach_conn(s, conn)

    s.add_request(_make_real_req("inf", 8 * BS + 4, h, 1))
    s.schedule()
    s.add_request(_make_real_req("head", 6 * BS + 8, h, 2))
    s.schedule()
    assert s._paw_head_deferred == ("head", 6)

    # While 8/12 are in flight, a 5-block load sorted ahead cannot steal room.
    s.add_request(_preempted(_make_real_req("blocked", 5 * BS + 4, h, 3)))
    s.schedule()
    assert conn.started == ["inf"]

    # Release inf and drop blocked: tiny (2) sorted ahead of head (6) backfills
    # because 0 + 2 + 6 <= 12, and head also admits right behind it.
    s.finish_requests(["blocked"], RequestStatus.FINISHED_ABORTED)
    s.finished_recving_kv_req_ids.add("inf")
    s.add_request(_preempted(_make_real_req("tiny", 2 * BS + 4, h, 4)))
    s.schedule()
    assert conn.started == ["inf", "tiny", "head"]


def test_unreached_head_does_not_block_loads(sched_model_config, monkeypatch):
    """With zero blocks in flight, a latched head with a long cold tail is
    promoted so cold prompts cannot exhaust the token budget ahead of it and
    stall waiting loads."""
    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
        max_num_batched_tokens=64,
    )
    ext = {"inf": 9 * BS, "head": 20 * BS, "hot": 3 * BS}
    conn = _FakeAsyncOffloadConnector(ext)
    _attach_conn(s, conn)

    s.add_request(_make_real_req("inf", 9 * BS + 8, h, 1))
    s.schedule()
    s.add_request(_make_real_req("head", 20 * BS + 1500, h, 2))
    s.schedule()
    assert s._paw_head_deferred == ("head", 20)

    s.finished_recving_kv_req_ids.add("inf")
    s.add_request(_make_real_req("cold", 1280, h, 3))
    s.add_request(_make_real_req("hot", 3 * BS + 4, h, 4))
    for _ in range(3):
        s.schedule()
    assert "head" in conn.started


def test_pending_none_load_refunds_immediately_within_same_step(
    sched_model_config, monkeypatch
):
    """When upstream skips a request (connector returns ext_tokens=None), its
    tentative charge is refunded immediately before the next waiting request
    so neither normal loads nor an oversize load stalls."""
    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
    )
    ext = {"pending": 10 * BS, "a": 4 * BS, "b": 4 * BS, "c": 4 * BS}
    conn = _FakeAsyncOffloadConnector(ext, none_ids={"pending"})
    _attach_conn(s, conn)
    for idx, (rid, blks) in enumerate(
        [("pending", 10), ("a", 4), ("b", 4), ("c", 4)], start=1
    ):
        s.add_request(_make_real_req(rid, blks * BS + 4, h, idx))
    s.schedule()
    assert conn.started == ["a", "b", "c"]

    s2, h2 = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
    )
    conn2 = _FakeAsyncOffloadConnector(
        {"pending": 3 * BS, "giant": 20 * BS}, none_ids={"pending"}
    )
    _attach_conn(s2, conn2)
    s2.add_request(_make_real_req("pending", 3 * BS + 4, h2, 1))
    s2.add_request(_make_real_req("giant", 20 * BS + 8, h2, 2))
    s2.schedule()
    assert conn2.started == ["giant"]


def test_sync_admission_is_not_counted_after_a_delayed_free(
    sched_model_config, monkeypatch
):
    """A request that passed the gate but ran synchronously (never entering
    WAITING_FOR_REMOTE_KVS) is settled at the end of schedule() so a later
    delayed free does not miscount it as an in-flight load."""

    class _NothingToLoad(_FakeAsyncOffloadConnector):
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return 0, False

    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
        max_num_batched_tokens=64,
    )
    conn = _NothingToLoad({"p": 2 * BS}, delay_free=True)
    _attach_conn(s, conn)
    s.add_request(_make_real_req("p", 2 * BS + 8, h, 1))
    s.schedule()
    s.finish_requests(["p"], RequestStatus.FINISHED_STOPPED)
    assert "p" in s.requests
    s._refresh_inflight_loads()
    assert (s._paw_inflight_loads, s._paw_inflight_load_blocks) == (0, 0)


def test_aborted_inflight_load_keeps_budget_until_delayed_free_completes(
    sched_model_config, monkeypatch
):
    """Aborting an in-flight load removes it from kv_holding_waiting while its
    HBM blocks remain pinned via delayed free; the gate keeps counting those
    blocks until _free_blocks actually releases them."""
    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
    )
    ext = {"aborted": 10 * BS, "next": 6 * BS}
    conn = _FakeAsyncOffloadConnector(ext, delay_free=True)
    _attach_conn(s, conn)

    r_ab = _make_real_req("aborted", 10 * BS + 8, h, 1)
    s.add_request(r_ab)
    s.schedule()
    assert conn.started == ["aborted"]

    s.finish_requests(["aborted"], RequestStatus.FINISHED_ABORTED)
    s.add_request(_make_real_req("next", 6 * BS + 8, h, 2))
    s.schedule()
    assert s._paw_inflight_loads == 1
    assert s._paw_inflight_load_blocks == 10
    assert "next" not in conn.started

    s._free_blocks(r_ab)
    s.schedule()
    assert "next" in conn.started


def test_distinct_block_ids_for_shared_prefixes_and_multi_group_kv(
    sched_model_config, monkeypatch
):
    """Reconciled block count counts distinct non-null block_ids across shared
    prefixes and multi-group KV caches."""
    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 25},
        max_num_batched_tokens=512,
    )
    prefix = [7_000_000 + i for i in range(10 * BS)]
    s.add_request(_make_real_req("warm", 10 * BS + 1, h, 1, prefix=prefix))
    s.schedule()
    s.finish_requests(["warm"], RequestStatus.FINISHED_ABORTED)

    ext = {"f0": 12 * BS, "f1": 12 * BS}
    conn = _FakeAsyncOffloadConnector(ext)
    _attach_conn(s, conn)
    s.add_request(_make_real_req("f0", 12 * BS + 4, h, 2, prefix=prefix))
    s.add_request(_make_real_req("f1", 12 * BS + 4, h, 3, prefix=prefix))
    s.schedule()
    assert set(conn.started) == {"f0", "f1"}
    s._refresh_inflight_loads()
    assert s._paw_inflight_load_blocks == 14

    groups = [
        KVCacheGroupSpec(
            ["a"],
            FullAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
            ),
        ),
        KVCacheGroupSpec(
            ["b"],
            FullAttentionSpec(
                block_size=64, num_kv_heads=2, head_size=64, dtype=torch.float16
            ),
        ),
    ]
    s2, h2 = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 100},
        groups=groups,
        block_size=64,
        hash_block_size=16,
    )
    conn2 = _FakeAsyncOffloadConnector({"m": 320}, group_ids=(0, 1))
    _attach_conn(s2, conn2)
    s2.add_request(_make_real_req("m", 320 + 16, h2, 1))
    s2.schedule()
    assert s2._paw_inflight_load_blocks == 25
    s2._refresh_inflight_loads()
    assert s2._paw_inflight_load_blocks == 25


def test_reservation_and_admission_parity_including_failed_loads(
    sched_model_config, monkeypatch
):
    """Reservation simulation matches admission on same-step caps, persisted
    heads from an earlier step, and failed-load retries."""
    s, h = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={
            "paw_external_weight": 1.0,
            "paw_max_inflight_load_blocks": 12,
        },
        max_num_batched_tokens=64,
    )
    ext = {"inf": 8 * BS, "ext_big": 10 * BS, "ext_small": 3 * BS}
    conn = _FakeAsyncOffloadConnector(ext)
    _attach_conn(s, conn)

    s.add_request(_make_real_req("running_big", 256, h, 1))
    s.add_request(_make_real_req("inf", 8 * BS + 8, h, 2))
    out1 = s.schedule()
    assert out1.num_scheduled_tokens == {"running_big": 64}
    assert conn.started == ["inf"]

    s.add_request(_make_real_req("ext_big", 10 * BS + 16, h, 3))
    s.add_request(_make_real_req("ext_small", 3 * BS + 32, h, 4))
    out2 = s.schedule()
    assert out2.num_scheduled_tokens == {"running_big": 64}
    assert s._window_cold == []
    assert conn.started == ["inf"]

    # On a subsequent step after head has latched in admission, a preempted
    # small load sorted ahead of head is blocked in BOTH reservation and
    # admission so running_big keeps the full 64-token chunk.
    s2, h2 = _build_real_scheduler(
        sched_model_config,
        monkeypatch,
        additional_config={"paw_max_inflight_load_blocks": 12},
        max_num_batched_tokens=64,
    )
    conn2 = _FakeAsyncOffloadConnector(
        {"inf": 8 * BS, "ext_big": 10 * BS, "ext_tiny": 3 * BS}
    )
    _attach_conn(s2, conn2)
    s2.add_request(_make_real_req("inf", 8 * BS + 8, h2, 1))
    s2.schedule()
    s2.add_request(_make_real_req("ext_big", 10 * BS + 16, h2, 2))
    s2.schedule()
    assert s2._paw_head_deferred == ("ext_big", 10)
    s2.add_request(_make_real_req("running_big", 512, h2, 3))
    s2.schedule()
    s2.add_request(_preempted(_make_real_req("ext_tiny", 3 * BS + 4, h2, 4)))
    out3 = s2.schedule()
    assert conn2.started == ["inf"]
    assert out3.num_scheduled_tokens == {"running_big": 64}

    inf_req = s.requests["inf"]
    inf_req.num_computed_tokens = 0
    s.failed_recving_kv_req_ids.add("inf")
    s.finished_recving_kv_req_ids.add("inf")
    assert s._would_start_external_load(inf_req) is True


def test_stale_estimate_respects_current_hbm_hit_and_combined_caps():
    """Stale cache never under-estimates below current HBM hit, and combined
    count + block caps enforce whichever limit is tighter."""
    now = time.time()
    bs = 1024
    r_stale = _make_request("r_stale", num_tokens=60 * bs, arrival_time=now - 5)
    s = _make_scheduler([r_stale], {"r_stale": 50 * bs})
    s.block_size = bs
    s._paw_external_cache = {"r_stale": (0, len(r_stale.block_hashes), 5 * bs, -100)}
    assert s._estimated_inflight_load_blocks(r_stale) == 50

    reqs = [
        _make_request(f"r{i}", num_tokens=20 * bs + 10, arrival_time=now - (5 - i))
        for i in range(4)
    ]
    for r in reqs:
        r.status = RequestStatus.WAITING
    s2 = _make_scheduler(reqs, {r.request_id: 5 * bs for r in reqs})
    s2.block_size = bs
    s2._paw_probe = SimpleNamespace(
        peek_external_prefix_tokens=lambda req, local: 15 * bs
    )
    s2._paw_external_cache = {}
    s2._paw_step_has_ext = {}
    s2._paw_max_inflight_loads = 3
    s2._paw_max_inflight_load_blocks = 35
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True
    ):
        s2._refresh_inflight_loads()
        assert s2._handle_blocked_waiting_request(reqs[0]) is True
        assert s2._paw_inflight_load_blocks == 20
        assert s2._handle_blocked_waiting_request(reqs[1]) is False
        s2._paw_max_inflight_load_blocks = 100
        s2._paw_head_deferred = None
        assert s2._handle_blocked_waiting_request(reqs[1]) is True
        assert s2._handle_blocked_waiting_request(reqs[2]) is True
        assert s2._handle_blocked_waiting_request(reqs[3]) is False
