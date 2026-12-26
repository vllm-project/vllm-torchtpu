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
"""Stage-3 producer pending-send backpressure in PrefixAwareScheduler and
PrefillSpacingScheduler."""

from __future__ import annotations

import logging
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorOutput,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import prefix_aware_scheduler as paw
from vllm_torchtpu.core.prefill_spacing_scheduler import (
    PrefillSpacingScheduler,
    SyncPrefillSpacingScheduler,
)
from vllm_torchtpu.core.prefix_aware_scheduler import (
    PrefixAwareScheduler,
    SyncPrefixAwareScheduler,
)
from vllm_torchtpu.core.stage3_send_backpressure import Stage3SendBackpressureProbe
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)

BLOCK_SIZE = 16
MODEL = "facebook/opt-125m"
T0 = 1_000_000.0


@pytest.fixture(scope="module")
def model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


class _FakeBackpressureConnector(KVConnectorBase_V1):
    """Minimal connector implementing Stage3SendBackpressureProbe,
    ExternalPrefixProbe, AsyncExternalPrefixProbe, and QueuedPrefixToucher."""

    def __init__(
        self,
        pending_pages: int = 0,
        ext_tokens: int = 0,
        *,
        supported: bool = True,
        kv_transfer_config: KVTransferConfig | None = None,
    ) -> None:
        self.pending_pages = pending_pages
        self.ext_tokens = ext_tokens
        self._supported = supported
        self._kv_transfer_config = kv_transfer_config
        self.bp_calls = 0
        self.peek_calls = 0
        self.touch_calls = 0
        self.matched_calls = 0

    @property
    def stage3_send_backpressure_supported(self) -> bool:
        return self._supported

    def stage3_pending_send_pages(self) -> int:
        self.bp_calls += 1
        return self.pending_pages if self._supported else 0

    @property
    def external_loads_are_async(self) -> bool:
        return True

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        self.peek_calls += 1
        return self.ext_tokens

    def touch_queued_prefix(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        self.touch_calls += 1
        return (1, 0)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        self.matched_calls += 1
        if self.ext_tokens > 0 and num_computed_tokens == 0:
            return self.ext_tokens, True
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens) -> None:
        pass

    def request_finished(self, request, block_ids):
        return False, None

    def get_loaded_kv_cache_group_ids(self, request):
        return (0,)

    def build_connector_meta(self, scheduler_output):
        return None

    def start_load_kv(self, forward_context, **kwargs) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass


def _build_scheduler(
    model_config,
    monkeypatch,
    *,
    cls=PrefillSpacingScheduler,
    high: int = 256,
    low: int = 0,
    srpt: bool = True,
    max_num_batched_tokens: int = 64,
    num_blocks: int = 64,
    mru_interval_s: float = 0.0,
    coalesce_tokens: int = 0,
    tpot_target_ms: float = 0.0,
    dp_size: int = 1,
    enable_ep: bool = False,
    kv_transfer_config: KVTransferConfig | None = None,
    additional_config: dict | None = None,
    disable_idle_sleep: bool = True,
):
    monkeypatch.setenv("VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES", str(high))
    monkeypatch.setenv("VLLM_TPU_STAGE3_SEND_BACKPRESSURE_RESUME_PAGES", str(low))
    monkeypatch.setenv("VLLM_TPU_PREFILL_SRPT", "1" if srpt else "0")
    monkeypatch.setenv("VLLM_TPU_PREFILL_SPACING_FRAC", "0.0")
    monkeypatch.setenv("VLLM_TPU_QUEUED_MRU_REFRESH_INTERVAL_S", str(mru_interval_s))
    monkeypatch.setenv("VLLM_TPU_PREFILL_COALESCE_TOKENS", str(coalesce_tokens))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_TARGET_MS", str(tpot_target_ms))
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=issubclass(cls, AsyncScheduler),
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config=additional_config or {},
    )
    if dp_size > 1:
        vllm_config.parallel_config.data_parallel_size = dp_size
    if enable_ep:
        vllm_config.parallel_config.enable_expert_parallel = True
    if kv_transfer_config is not None:
        vllm_config.kv_transfer_config = kv_transfer_config
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    sched = cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    if disable_idle_sleep:
        sched._stage3_bp_idle_sleep_s = 0.0
    init_none_hash(sha256)
    return sched, get_request_block_hasher(BLOCK_SIZE, sha256)


def _req(
    rid: str,
    num_tokens: int,
    hasher,
    seed: int,
    arrival: float = T0,
    max_tokens: int = 1,
) -> Request:
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    r = Request(rid, prompt, params, None, block_hasher=hasher)
    r.arrival_time = arrival
    return r


def test_envs_default_off_and_skip_compile_cache(monkeypatch):
    for key in (
        "VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES",
        "VLLM_TPU_STAGE3_SEND_BACKPRESSURE_RESUME_PAGES",
    ):
        monkeypatch.delenv(key, raising=False)
        assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert key not in tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES == 0
    assert envs.VLLM_TPU_STAGE3_SEND_BACKPRESSURE_RESUME_PAGES == 0


def test_default_off_zero_never_pauses_or_probes_in_schedule(model_config, monkeypatch):
    sched, hasher = _build_scheduler(
        model_config, monkeypatch, high=0, max_num_batched_tokens=64
    )
    conn = _FakeBackpressureConnector(pending_pages=10_000)
    sched.connector = conn
    sched.add_request(_req("r0", 32, hasher, seed=5))
    out = sched.schedule()
    assert out.num_scheduled_tokens == {"r0": 32}
    assert conn.bp_calls == 0
    assert sched._stage3_bp_paused is False


def test_hysteresis_pause_resume_and_clamped_low_warns(
    model_config, monkeypatch, caplog
):
    sched, _ = _build_scheduler(model_config, monkeypatch, high=256, low=0)
    assert sched._stage3_bp_high == 256
    assert sched._stage3_bp_low == 128

    conn = _FakeBackpressureConnector(pending_pages=0)
    sched.connector = conn
    assert isinstance(conn, Stage3SendBackpressureProbe)

    # Below high watermark (including 0 when staging has room): never trips.
    conn.pending_pages = 255
    assert sched._update_stage3_send_backpressure() is False
    assert sched._stage3_bp_pauses == 0

    # Hits high watermark -> enters paused state.
    conn.pending_pages = 256
    assert sched._update_stage3_send_backpressure() is True
    assert sched._stage3_bp_pauses == 1

    # Between low and high -> stays paused (hysteresis prevents chatter).
    conn.pending_pages = 129
    assert sched._update_stage3_send_backpressure() is True

    # Drops to low watermark -> resumes cleanly.
    conn.pending_pages = 128
    assert sched._update_stage3_send_backpressure() is False

    # Unsupported probe is ignored without tripping.
    conn_off = _FakeBackpressureConnector(pending_pages=999, supported=False)
    sched.connector = conn_off
    assert sched._update_stage3_send_backpressure() is False

    # Explicit low >= high logs a warning and clamps strictly below high.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=paw.logger.name):
        sched2, _ = _build_scheduler(model_config, monkeypatch, high=100, low=500)
    assert sched2._stage3_bp_low == 99
    assert any("clamping to 99" in r.message for r in caplog.records)

    # Producer without a supported backpressure connector logs a warning.
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    monkeypatch.setattr(
        KVConnectorFactory,
        "create_connector",
        classmethod(
            lambda _cls, config, role, kv_cache_config=None: _FakeBackpressureConnector(
                supported=False,
                kv_transfer_config=config.kv_transfer_config,
            )
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=paw.logger.name):
        _build_scheduler(
            model_config,
            monkeypatch,
            high=256,
            kv_transfer_config=KVTransferConfig(
                kv_connector="TPUConnector", kv_role="kv_producer"
            ),
        )
    assert any("inactive" in r.message for r in caplog.records)


@pytest.mark.parametrize("cls", [PrefillSpacingScheduler, SyncPrefillSpacingScheduler])
def test_running_chunk_unthrottled_while_waiting_paused_o1(
    model_config, monkeypatch, cls
):
    """When backpressure trips, RUNNING prefill chunks must NOT be cut by
    _plan_reserve for paused WAITING requests, WAITING requests must not enter
    deferred_waiting, and _pause_state / prefill_capacity_bound must restore."""
    sched, hasher = _build_scheduler(
        model_config,
        monkeypatch,
        cls=cls,
        high=256,
        max_num_batched_tokens=64,
    )
    conn = _FakeBackpressureConnector(pending_pages=0)
    sched.connector = conn

    # Admit one long request (192 tokens -> 3 chunks of 64) before pause trips.
    long_req = _req("long", 192, hasher, seed=1, arrival=T0)
    sched.add_request(long_req)
    out0 = sched.schedule()
    assert out0.num_scheduled_tokens == {"long": 64}
    assert long_req in sched.running
    assert long_req.is_prefill_chunk

    # Add two short waiting requests (16 tok each) that would normally cut
    # `long` via _plan_reserve, then trip Stage-3 backpressure.
    short1 = _req("short1", 16, hasher, seed=2, arrival=T0 + 1.0)
    short2 = _req("short2", 16, hasher, seed=3, arrival=T0 + 2.0)
    sched.add_request(short1)
    sched.add_request(short2)
    conn.pending_pages = 300
    sched.prefill_capacity_bound = True

    out1 = sched.schedule()
    # RUNNING chunk gets the full 64-token budget (not cut to 32 for short1/2!).
    assert out1.num_scheduled_tokens == {"long": 64}
    assert sched._reserve == {}
    # Waiting requests were skipped in O(1) via PAUSED_NEW, never deferred.
    assert "short1" not in out1.num_scheduled_tokens
    assert "short2" not in out1.num_scheduled_tokens
    assert len(sched.waiting) == 2
    assert len(sched.deferred_waiting) == 0
    assert sched._pause_state == PauseState.UNPAUSED
    assert sched.prefill_capacity_bound is True

    # Final chunk of `long` finishes; waiting still held; then 0-token drain step.
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens == {"long": 64}
    sched.finish_requests(["long"], RequestStatus.FINISHED_LENGTH_CAPPED)
    out3 = sched.schedule()
    assert out3.total_num_scheduled_tokens == 0
    assert len(sched.waiting) == 2
    assert len(sched.deferred_waiting) == 0
    assert sched._pause_state == PauseState.UNPAUSED

    # Drain clears pending_send_pages -> next step admits short1 & short2.
    conn.pending_pages = 64
    out4 = sched.schedule()
    assert set(out4.num_scheduled_tokens) == {"short1", "short2"}


def test_no_paw_step_advance_or_external_probe_storm_while_paused(
    model_config, monkeypatch
):
    """Paused drain steps must NOT advance _paw_step or invoke external prefix
    warmth probes (even with _paw_head_deferred set), while still refreshing
    wall-clock-gated queued MRU."""
    sched, hasher = _build_scheduler(
        model_config,
        monkeypatch,
        high=256,
        mru_interval_s=30.0,
        additional_config={"paw_max_inflight_load_blocks": 8},
    )
    conn = _FakeBackpressureConnector(pending_pages=300, ext_tokens=32)
    sched.connector = conn
    sched._paw_probe = conn

    r1 = _req("r1", 64, hasher, seed=10)
    r2 = _req("r2", 64, hasher, seed=11)
    sched.add_request(r1)
    sched.add_request(r2)
    # Seed a deferred head reservation (P1-3 regression check).
    sched._paw_head_deferred = ("r1", 4)
    paw_step_before = sched._paw_step

    for _ in range(5):
        out = sched.schedule()
        assert out.total_num_scheduled_tokens == 0

    assert sched._paw_step == paw_step_before
    assert sched._paw_head_deferred == ("r1", 4)
    assert conn.peek_calls == 0
    assert conn.matched_calls == 0
    # Wall-clock-gated queued MRU touched each queued request exactly once.
    assert conn.touch_calls == 2


def test_kv_holding_waiting_finalizes_while_paused_and_no_new_loads_start(
    model_config, monkeypatch
):
    """Already-in-flight WAITING_FOR_REMOTE_KVS requests in kv_holding_waiting
    must finalize cleanly when they land during pause, while waiting requests
    must NOT launch new async external loads."""
    sched, hasher = _build_scheduler(
        model_config,
        monkeypatch,
        high=256,
        max_num_batched_tokens=64,
    )
    conn = _FakeBackpressureConnector(pending_pages=0, ext_tokens=32)
    sched.connector = conn
    sched._paw_probe = conn

    # Step 1 (unpaused): r_load starts an async external load -> kv_holding_waiting.
    r_load = _req("r_load", 64, hasher, seed=20)
    sched.add_request(r_load)
    out0 = sched.schedule()
    assert out0.total_num_scheduled_tokens == 0
    assert r_load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r_load in sched.kv_holding_waiting
    assert conn.matched_calls == 1

    # Add r_new to waiting, then trip backpressure.
    r_new = _req("r_new", 64, hasher, seed=21)
    sched.add_request(r_new)
    conn.pending_pages = 300

    # While r_load is still transferring, 0 tokens scheduled and r_new never probes.
    out1 = sched.schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert conn.matched_calls == 1
    assert r_new in sched.waiting

    # r_load completes its async load -> finalizes & runs tail even while paused;
    # r_new stays untouched in waiting (no new async load launched).
    sched.finished_recving_kv_req_ids.add("r_load")
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens == {"r_load": 32}
    assert r_load.status == RequestStatus.RUNNING
    assert conn.matched_calls == 1
    assert r_new in sched.waiting


def test_coalesce_and_tpot_hold_ignore_paused_waiting(model_config, monkeypatch):
    """While paused, coalesce/TPOT holds must ignore paused self.waiting so
    RUNNING prefill chunks are never deferred due to empty _window_cold."""
    import time as _time

    sched, hasher = _build_scheduler(
        model_config,
        monkeypatch,
        cls=SyncPrefillSpacingScheduler,
        high=256,
        max_num_batched_tokens=64,
        coalesce_tokens=256,
    )
    conn = _FakeBackpressureConnector(pending_pages=0)
    sched.connector = conn
    now = _time.time()

    # Admit a decoder (finishes prompt on step 0, decodes on step 1) and a
    # running prefill chunk with fresh arrival time (< coalesce_max_wait_s).
    dec = _req("dec", 16, hasher, seed=50, arrival=now, max_tokens=8)
    sched.add_request(dec)
    out0 = sched.schedule()
    assert out0.num_scheduled_tokens == {"dec": 16}
    dec.append_output_token_ids(1)

    chunk = _req("chunk", 128, hasher, seed=51, arrival=now, max_tokens=2)
    sched.add_request(chunk)
    sched.coalesce_tokens = 0
    out1 = sched.schedule()
    assert "chunk" in out1.num_scheduled_tokens
    assert chunk.is_prefill_chunk
    dec.append_output_token_ids(2)

    # Re-enable coalesce_tokens=256, add a fresh waiting request, and trip
    # Stage-3 backpressure. Coalesce hold must NOT defer the running `chunk`
    # even while `dec` is actively decoding.
    sched.coalesce_tokens = 256
    sched.add_request(_req("wait_fresh", 128, hasher, seed=52, arrival=now))
    conn.pending_pages = 300
    out2 = sched.schedule()
    assert "dec" in out2.num_scheduled_tokens
    assert "chunk" in out2.num_scheduled_tokens
    assert out2.num_scheduled_tokens["chunk"] > 0
    assert sched._coalesce_steps == 0
    assert "wait_fresh" not in out2.num_scheduled_tokens
    dec.append_output_token_ids(3)

    # Once `chunk` finishes and only `dec` + paused `wait_fresh` remain,
    # `_hold_for_tpot` must see `pending=False` (paused waiting is hidden).
    # Choose tpot_target_s so `_short_of_slack` is genuinely True
    # (slack = 0.03*7 - (0.05 + 5*0.02) = 0.06s in (0, 0.08s)).
    sched.finish_requests(["chunk"], RequestStatus.FINISHED_LENGTH_CAPPED)
    sched.tpot_target_s = 0.03
    sched._step_s["decode"] = 0.02
    sched._step_s["long"] = 0.10
    sched._seen_out["dec"] = dec.num_output_tokens
    sched._decode_t0["dec"] = _time.monotonic() - 0.05
    sched._held_since = None
    out3 = sched.schedule()
    assert out3.num_scheduled_tokens == {"dec": 1}
    assert sched._held_since is None


def test_idle_drain_sleep_only_when_empty_and_paused_and_off_for_dp_lockstep(
    model_config, monkeypatch
):
    sched, hasher = _build_scheduler(
        model_config,
        monkeypatch,
        high=256,
        max_num_batched_tokens=64,
        disable_idle_sleep=False,
    )
    assert sched._stage3_bp_idle_sleep_s == paw._STAGE3_BP_IDLE_SLEEP_S
    conn = _FakeBackpressureConnector(pending_pages=0)
    sched.connector = conn

    sleeps: list[float] = []
    fake_time = SimpleNamespace(
        time=paw.time.time,
        monotonic=paw.time.monotonic,
        sleep=lambda s: sleeps.append(s),
    )
    monkeypatch.setattr(paw, "time", fake_time)

    # Unpaused empty step -> no sleep.
    sched.schedule()
    assert sleeps == []

    # Admit a chunked request, then trip pause: running step -> no sleep.
    r = _req("run1", 128, hasher, seed=30)
    sched.add_request(r)
    sched.schedule()
    conn.pending_pages = 300
    sched.schedule()
    assert sleeps == []

    # Finish running -> empty paused drain step -> sleeps exactly once.
    sched.finish_requests(["run1"], RequestStatus.FINISHED_LENGTH_CAPPED)
    sched.add_request(_req("w1", 32, hasher, seed=31))
    out = sched.schedule()
    assert out.total_num_scheduled_tokens == 0
    assert sleeps == [paw._STAGE3_BP_IDLE_SLEEP_S]

    # EP/MoE DP lockstep disables idle sleep so paused ranks never stall peers.
    dp_sched, _ = _build_scheduler(
        model_config,
        monkeypatch,
        high=256,
        dp_size=2,
        enable_ep=True,
        disable_idle_sleep=False,
    )
    assert dp_sched._stage3_bp_idle_sleep_s == 0.0


@pytest.mark.parametrize("cls", [PrefixAwareScheduler, SyncPrefixAwareScheduler])
def test_prefix_aware_scheduler_standalone_backpressure(model_config, monkeypatch, cls):
    """Plain PrefixAwareScheduler / SyncPrefixAwareScheduler (without
    PrefillSpacingScheduler) also pause WAITING admissions, keep _paw_step
    frozen, and sleep on empty paused drain steps."""
    sched, hasher = _build_scheduler(
        model_config,
        monkeypatch,
        cls=cls,
        high=256,
        max_num_batched_tokens=64,
        disable_idle_sleep=False,
    )
    conn = _FakeBackpressureConnector(pending_pages=300, ext_tokens=16)
    sched.connector = conn
    sched._paw_probe = conn

    sleeps: list[float] = []
    fake_time = SimpleNamespace(
        time=paw.time.time,
        monotonic=paw.time.monotonic,
        sleep=lambda s: sleeps.append(s),
    )
    monkeypatch.setattr(paw, "time", fake_time)

    sched.add_request(_req("p1", 32, hasher, seed=40))
    step0 = sched._paw_step
    out = sched.schedule()
    assert out.total_num_scheduled_tokens == 0
    assert sched._paw_step == step0
    assert conn.peek_calls == 0
    assert conn.matched_calls == 0
    assert not sched.kv_holding_waiting
    assert len(sched.waiting) == 1
    assert sched._pause_state == PauseState.UNPAUSED
    assert sleeps == [paw._STAGE3_BP_IDLE_SLEEP_S]

    conn.pending_pages = 0
    out2 = sched.schedule()
    # ext_tokens=16 triggers an async external load (WAITING_FOR_REMOTE_KVS)
    # on resume, advancing _paw_step and probing external prefix warmth.
    assert out2.total_num_scheduled_tokens == 0
    assert sched._paw_step == step0 + 1
    assert conn.matched_calls == 1
    assert sched.kv_holding_waiting
    sched.finished_recving_kv_req_ids.add("p1")
    out3 = sched.schedule()
    assert out3.num_scheduled_tokens == {"p1": 16}


def test_connector_and_multi_connector_backpressure_aggregation():
    # _PackedStage3WirePending unions live and takes max pending_send_pages.
    m0 = tc._PackedStage3WirePending(live={"r1"}, pending_send_pages=120)
    m1 = tc._PackedStage3WirePending(live={"r2"}, pending_send_pages=340)
    agg = m0.aggregate(m1)
    assert agg.live == {"r1", "r2"}
    assert agg.pending_send_pages == 340

    # TPURaidenConnectorScheduler updates _stage3_pending_send_pages and gates on
    # (is_producer and _stage3_early_source_release).
    rs = tc.TPURaidenConnectorScheduler.__new__(tc.TPURaidenConnectorScheduler)
    rs.is_producer = True
    rs._stage3_early_source_release = True
    rs._stage3_finished_sends = OrderedDict()
    rs._stage3_draining_sends = set()
    rs._stage3_pending_send_pages = 0

    out = KVConnectorOutput(kv_connector_worker_meta=agg)
    rs.update_connector_output(out)
    assert rs.stage3_send_backpressure_supported is True
    assert rs.stage3_pending_send_pages() == 340

    # Consumer or non-early-release producer reports unsupported and 0.
    rs.is_producer = False
    assert rs.stage3_send_backpressure_supported is False
    assert rs.stage3_pending_send_pages() == 0
    rs.is_producer = True
    rs._stage3_early_source_release = False
    assert rs.stage3_send_backpressure_supported is False
    assert rs.stage3_pending_send_pages() == 0
    rs._stage3_early_source_release = True

    # TPUConnector & TPUMultiConnector bridge the protocol cleanly.
    c_raiden = tc.TPUConnector.__new__(tc.TPUConnector)
    c_raiden.connector_scheduler = rs
    c_raiden.connector_worker = None
    assert isinstance(c_raiden, Stage3SendBackpressureProbe)
    assert c_raiden.stage3_send_backpressure_supported is True
    assert c_raiden.stage3_pending_send_pages() == 340

    other_child = MagicMock(spec=[])
    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [other_child, c_raiden]
    multi._child_cache = None
    assert isinstance(multi, Stage3SendBackpressureProbe)
    assert multi.stage3_send_backpressure_supported is True
    assert multi.stage3_pending_send_pages() == 340

    # Drain to 0 reflected immediately.
    rs.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=tc._PackedStage3WirePending(
                live=set(), pending_send_pages=0
            )
        )
    )
    assert multi.stage3_pending_send_pages() == 0
