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
"""Unit tests for engine-core KV load pacing and L3 read telemetry."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
from vllm.config import ModelConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

import vllm_torchtpu.envs as tpu_envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import kv_load_pacing
from vllm_torchtpu.offload import raiden_store

_TESTS_DIR = Path(__file__).resolve().parents[1]


def _load_decode_harness():
    spec = importlib.util.spec_from_file_location(
        "_kv_pacing_decode_harness",
        _TESTS_DIR / "test_raiden_pd_decode_scheduler.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def _opt_model_config(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("opt_pacing_cfg")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "hidden_size": 64,
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "ffn_dim": 128,
                "max_position_embeddings": 2048,
                "vocab_size": 1000,
            }
        )
    )
    return ModelConfig(
        model=str(model_dir),
        tokenizer=str(model_dir),
        skip_tokenizer_init=True,
        dtype="float16",
        seed=42,
        max_model_len=2048,
    )


def _req(
    computed: int = 0,
    params: dict | None = None,
    skip_prefix_cache: bool = False,
):
    return SimpleNamespace(
        num_computed_tokens=computed,
        kv_transfer_params=params,
        skip_reading_prefix_cache=skip_prefix_cache,
    )


def test_starts_remote_load_classification():
    assert kv_load_pacing.starts_remote_load(_req(params={"remote_id": "1"}))
    assert not kv_load_pacing.starts_remote_load(_req(params=None))
    assert not kv_load_pacing.starts_remote_load(_req(params={}))
    assert not kv_load_pacing.starts_remote_load(
        _req(params={"remote_id": "1", "_remote_kv_processed": True})
    )
    assert not kv_load_pacing.starts_remote_load(
        _req(computed=128, params={"remote_id": "1"})
    )
    assert not kv_load_pacing.starts_remote_load(
        _req(params={"remote_id": "1"}, skip_prefix_cache=True)
    )


@pytest.mark.parametrize(
    "kv_role,has_connector,want",
    [
        ("kv_consumer", True, 4),
        ("kv_producer", True, 0),
        (None, True, 0),
        ("kv_consumer", False, 0),
    ],
)
def test_scheduler_cap_gates_on_consumer_and_connector(kv_role, has_connector, want):
    transfer = SimpleNamespace(kv_role=kv_role) if kv_role is not None else None
    sched = SimpleNamespace(
        vllm_config=SimpleNamespace(kv_transfer_config=transfer),
        connector=object() if has_connector else None,
    )
    assert kv_load_pacing._scheduler_cap(sched, 4) == want


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_real_scheduler_pacing_caps_and_preserves_queue_order(
    _opt_model_config, scheduler_cls, monkeypatch
):
    """Real vLLM Scheduler/AsyncScheduler: cap=2 starts 2 remote loads per pass
    and re-queues skipped requests at the head in arrival order."""
    monkeypatch.setattr(Scheduler, "schedule", Scheduler.schedule)
    monkeypatch.setattr(
        Scheduler,
        "_handle_blocked_waiting_request",
        Scheduler._handle_blocked_waiting_request,
    )
    monkeypatch.setattr(kv_load_pacing, "_CAP", 0)
    kv_load_pacing.enable_kv_load_pacing(2)
    # Second call is idempotent without double-wrapping.
    kv_load_pacing.enable_kv_load_pacing(2)

    harness = _load_decode_harness()
    scheduler, hasher = harness._build_decode_scheduler(
        _opt_model_config, scheduler_cls, num_blocks=64
    )
    ids = [f"r{i}" for i in range(5)]
    for rid in ids:
        scheduler.add_request(
            Request(
                rid,
                list(range(1, 20)),
                SamplingParams(
                    max_tokens=4,
                    detokenize=False,
                    extra_args={"kv_transfer_params": {"remote": rid}},
                ),
                None,
                block_hasher=hasher,
            )
        )

    def loading():
        return [
            rid
            for rid in ids
            if scheduler.requests[rid].status == RequestStatus.WAITING_FOR_REMOTE_KVS
        ]

    scheduler.schedule()
    assert loading() == ["r0", "r1"]
    assert [r.request_id for r in scheduler.waiting] == ["r2", "r3", "r4"]

    scheduler.schedule()
    assert loading() == ["r0", "r1", "r2", "r3"]
    assert [r.request_id for r in scheduler.waiting] == ["r4"]

    scheduler.schedule()
    assert loading() == ids
    assert list(scheduler.waiting) == []


def test_kv_load_pacing_cap_zero_uncaps_and_skips_non_remote(monkeypatch):
    class FakeScheduler:
        def __init__(self, kv_role: str):
            self.vllm_config = SimpleNamespace(
                kv_transfer_config=SimpleNamespace(kv_role=kv_role)
            )
            self.connector = object()

        def _handle_blocked_waiting_request(self, request) -> bool:
            return not getattr(request, "blocked", False)

        def schedule(self, requests):
            return [r for r in requests if self._handle_blocked_waiting_request(r)]

    sched_mod = ModuleType("vllm.v1.core.sched.scheduler")
    sched_mod.Scheduler = FakeScheduler
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", sched_mod)
    monkeypatch.setattr(kv_load_pacing, "_CAP", 0)

    kv_load_pacing.enable_kv_load_pacing(1)
    consumer = FakeScheduler("kv_consumer")
    blocked = _req(params={"id": "blk"})
    blocked.blocked = True
    preempted = _req(computed=256, params={"id": "pre"})
    landed = _req(params={"id": "land", "_remote_kv_processed": True})
    r1 = _req(params={"id": "1"})
    r2 = _req(params={"id": "2"})
    assert consumer.schedule([blocked, preempted, r1, landed, r2]) == [
        preempted,
        r1,
        landed,
    ]

    kv_load_pacing.enable_kv_load_pacing(0)
    assert consumer.schedule([r1, r2]) == [r1, r2]


def test_kv_load_pacing_rejects_negative_cap():
    with pytest.raises(ValueError, match=">= 0"):
        kv_load_pacing.enable_kv_load_pacing(-1)


def test_apply_engine_core_pacing_env_and_compile_cache_ignored(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_LOAD_STARTS_PER_STEP", raising=False)
    assert tpu_envs.VLLM_TPU_KV_LOAD_STARTS_PER_STEP == 0
    assert "VLLM_TPU_KV_LOAD_STARTS_PER_STEP" in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    with mock.patch.object(kv_load_pacing, "enable_kv_load_pacing") as m_pace:
        kv_load_pacing.apply_engine_core_pacing()
        m_pace.assert_not_called()

        monkeypatch.setenv("VLLM_TPU_KV_LOAD_STARTS_PER_STEP", "4")
        kv_load_pacing.apply_engine_core_pacing()
        m_pace.assert_called_once_with(4)


def test_raiden_store_l3_counters_and_interval_logging(monkeypatch):
    mgr = raiden_store.RaidenOffloadingManager.__new__(
        raiden_store.RaidenOffloadingManager
    )
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    logged = []
    monkeypatch.setattr(
        raiden_store.logger,
        "info",
        lambda fmt, *args: logged.append(fmt % args),
    )

    # No counters moved yet -> no log emitted.
    mgr._maybe_log_l3(interval_s=30.0)
    assert logged == []

    mgr._l3_count("read_remote_calls", 0)
    assert mgr._l3_stats is None
    mgr._l3_count("lookup_remote_keys", 2)
    mgr._l3_count("read_remote_calls", 1)
    mgr._maybe_log_l3(interval_s=30.0)
    assert len(logged) == 1
    assert "lookup_remote_keys=2 read_remote_calls=1" in logged[0]

    # Within interval -> suppressed.
    now[0] = 115.0
    mgr._l3_count("read_remote_done_sub", 4)
    mgr._maybe_log_l3(interval_s=30.0)
    assert len(logged) == 1

    # Past interval -> emits updated cumulative totals.
    now[0] = 131.0
    mgr._maybe_log_l3(interval_s=30.0)
    assert len(logged) == 2
    assert "read_remote_done_sub=4" in logged[1]
