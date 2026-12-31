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
"""CPU unit tests for deferred finished-request KV block frees."""

from __future__ import annotations

import queue
import time
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.ray_executor_v2 import RayExecutorV2
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.additional_config_flags import DEFER_FIN_KEY
from vllm_torchtpu.core import defer_fin, spin_wait
from vllm_torchtpu.core.experimental.prefill_wave_scheduler import (
    PrefillWaveScheduler,
)
from vllm_torchtpu.core.experimental.srpt_prefill_scheduler import (
    SrptPrefillScheduler,
)

BLOCK_SIZE = 16
EOS_TOKEN_ID = 127


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-llama-defer-fin")
    LlamaConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=256,
    ).save_pretrained(model_dir)
    return str(model_dir)


def _create_real_scheduler(model: str, *, num_blocks: int) -> Scheduler:
    model_config = ModelConfig(
        model=model,
        tokenizer=model,
        dtype="float16",
        skip_tokenizer_init=True,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=256,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        disable_hybrid_kv_cache_manager=True,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config={DEFER_FIN_KEY: True},
    )
    register_all_kvcache_specs(vllm_config)
    kv_spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], kv_spec)],
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def _make_req(
    req_id: str, num_tokens: int, *, token_id: int = 1, max_tokens: int = 1
) -> Request:
    sampling_params = SamplingParams(ignore_eos=False, max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=req_id,
        prompt_token_ids=[token_id] * num_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _install_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defer_fin, "PENDING", defer_fin.collections.deque())
    monkeypatch.setattr(defer_fin, "_PENDING_COUNTS", {})
    monkeypatch.setattr(defer_fin, "_ORIG", {"free": Scheduler._free_request_blocks})
    monkeypatch.setattr(defer_fin, "_state", {"in_update": 0, "seq": 0})
    monkeypatch.setattr(defer_fin, "stats", dict.fromkeys(defer_fin.stats, 0))
    monkeypatch.setattr(
        Scheduler,
        "_free_request_blocks",
        defer_fin.make_free_request_blocks(Scheduler._free_request_blocks),
    )
    monkeypatch.setattr(
        Scheduler,
        "update_from_output",
        defer_fin.make_update_from_output(Scheduler.update_from_output),
    )
    monkeypatch.setattr(
        Scheduler,
        "schedule",
        defer_fin.make_schedule(Scheduler.schedule),
    )
    monkeypatch.setattr(
        Scheduler,
        "reset_prefix_cache",
        defer_fin.make_reset_prefix_cache(Scheduler.reset_prefix_cache),
    )
    monkeypatch.setattr(
        KVCacheManager,
        "allocate_slots",
        defer_fin.make_allocate_slots(KVCacheManager.allocate_slots),
    )


class TestDeferFin:
    def test_defer_in_update_and_drain_in_wait_idle_and_stale(self, monkeypatch):
        monkeypatch.setattr(defer_fin, "PENDING", defer_fin.collections.deque())
        monkeypatch.setattr(defer_fin, "_PENDING_COUNTS", {})
        monkeypatch.setattr(defer_fin, "_state", {"in_update": 0, "seq": 0})
        monkeypatch.setattr(defer_fin, "stats", dict.fromkeys(defer_fin.stats, 0))
        freed: list[str] = []

        class _FakeSched:
            def __init__(self):
                self.requests = {}
                self.can_free = True

            def _request_blocks_can_be_freed(self, _req):
                return self.can_free

            def _free_request_blocks(self, req):
                freed.append(req.request_id)

            def update_from_output(self, req):
                self._free_request_blocks(req)

            def schedule(self):
                return None

        monkeypatch.setitem(defer_fin._ORIG, "free", _FakeSched._free_request_blocks)
        _FakeSched._free_request_blocks = defer_fin.make_free_request_blocks(
            _FakeSched._free_request_blocks
        )
        _FakeSched.update_from_output = defer_fin.make_update_from_output(
            _FakeSched.update_from_output
        )
        _FakeSched.schedule = defer_fin.make_schedule(_FakeSched.schedule)

        sched = _FakeSched()
        sched._free_request_blocks(SimpleNamespace(request_id="abort-1"))
        assert freed == ["abort-1"]

        # Fenced frees (e.g. async KV consumer defer_block_free) must run
        # immediately so upstream records the current sched_step_seq fence.
        sched.can_free = False
        sched.update_from_output(SimpleNamespace(request_id="fenced-1"))
        assert freed == ["abort-1", "fenced-1"]
        assert len(defer_fin.PENDING) == 0
        sched.can_free = True

        sched.update_from_output(SimpleNamespace(request_id="fin-1"))
        sched.update_from_output(SimpleNamespace(request_id="fin-2"))
        assert freed == ["abort-1", "fenced-1"]
        assert len(defer_fin.PENDING) == 2

        # Allocating slots for a reused request_id (e.g. from a wait hook)
        # flushes the queued free for that request_id before allocating.
        alloc_calls: list[str] = []

        def _orig_alloc(_self, req):
            assert req.request_id in freed
            alloc_calls.append(req.request_id)
            return object()

        wrapped_alloc = defer_fin.make_allocate_slots(_orig_alloc)
        sched.update_from_output(SimpleNamespace(request_id="reused-wait"))
        assert len(defer_fin.PENDING) == 3
        wrapped_alloc(None, SimpleNamespace(request_id="reused-wait"))
        assert freed == ["abort-1", "fenced-1", "reused-wait"]
        assert alloc_calls == ["reused-wait"]
        assert "reused-wait" not in defer_fin._PENDING_COUNTS
        assert len(defer_fin.PENDING) == 2

        cond = SimpleNamespace()
        # Before OPEN_AFTER_NS elapses, note_wait does not drain.
        defer_fin.note_wait(cond)
        defer_fin.note_wait(cond)
        assert freed == ["abort-1", "fenced-1", "reused-wait"]
        assert len(defer_fin.PENDING) == 2

        # note_read resets _WAIT_START so a subsequent note_wait starts fresh.
        setattr(
            cond,
            defer_fin._WAIT_START,
            time.monotonic_ns() - defer_fin.OPEN_AFTER_NS - 10_000,
        )
        defer_fin.note_read(cond)
        assert getattr(cond, defer_fin._WAIT_START) == 0
        defer_fin.note_wait(cond)
        assert freed == ["abort-1", "fenced-1", "reused-wait"]
        assert len(defer_fin.PENDING) == 2

        # Once _WAIT_START exceeds OPEN_AFTER_NS, note_wait drains one entry.
        setattr(
            cond,
            defer_fin._WAIT_START,
            time.monotonic_ns() - defer_fin.OPEN_AFTER_NS - 10_000,
        )
        defer_fin.note_wait(cond)
        assert freed == ["abort-1", "fenced-1", "reused-wait", "fin-1"]
        assert "fin-1" not in defer_fin._PENDING_COUNTS

        # Re-added request id is flushed immediately on schedule() while an
        # unrelated queued entry stays in PENDING and is freed later.
        sched.update_from_output(SimpleNamespace(request_id="fin-keep"))
        assert len(defer_fin.PENDING) == 2
        sched.requests["fin-2"] = object()
        sched.schedule()
        assert freed == ["abort-1", "fenced-1", "reused-wait", "fin-1", "fin-2"]
        assert defer_fin.stats["readded"] == 2
        assert "fin-2" not in defer_fin._PENDING_COUNTS
        assert len(defer_fin.PENDING) == 1

        sched.update_from_output(SimpleNamespace(request_id="fin-3"))
        spin_wait.register_wait_hooks(on_idle=defer_fin._on_idle)
        try:
            q: queue.Queue = queue.Queue()
            eng = SimpleNamespace(input_queue=q)
            spin_wait.wrap_input_queue(eng)
            with pytest.raises(queue.Empty):
                q.get(block=True, timeout=0.001)
        finally:
            spin_wait.unregister_wait_hooks(on_idle=defer_fin._on_idle)
        assert freed == [
            "abort-1",
            "fenced-1",
            "reused-wait",
            "fin-1",
            "fin-2",
            "fin-keep",
            "fin-3",
        ]
        assert defer_fin._PENDING_COUNTS == {}

        sched.update_from_output(SimpleNamespace(request_id="fin-stale"))
        for _ in range(defer_fin.MAX_LAG - 1):
            sched.schedule()
            assert "fin-stale" not in freed
        sched.schedule()
        assert freed[-1] == "fin-stale"
        assert defer_fin.stats["stale"] == 1
        assert defer_fin._PENDING_COUNTS == {}

    def test_real_scheduler_pressure_flush_avoids_preemption_and_reset_flushes(
        self, tiny_model: str, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
        init_none_hash(sha256)
        _install_scoped(monkeypatch)

        # 3 total blocks (1 null + 2 usable): r1 uses 2 blocks and finishes,
        # leaving 0 free blocks until deferred free is flushed on pressure.
        sched = _create_real_scheduler(tiny_model, num_blocks=3)
        r1 = _make_req("r1", num_tokens=32, token_id=1, max_tokens=1)
        sched.add_request(r1)
        out1 = sched.schedule()
        assert out1.total_num_scheduled_tokens == 32
        mro = ModelRunnerOutput(
            req_ids=["r1"],
            sampled_token_ids=[[EOS_TOKEN_ID]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
        )
        sched.update_from_output(out1, mro)
        assert len(defer_fin.PENDING) == 1

        # Next request needs 2 blocks: allocate_slots returns None, flushes
        # PENDING ("pressure"), and retries cleanly without preemption.
        r2 = _make_req("r2", num_tokens=32, token_id=2, max_tokens=1)
        sched.add_request(r2)
        out2 = sched.schedule()
        assert out2.total_num_scheduled_tokens == 32
        assert defer_fin.stats["pressure"] == 1
        assert len(defer_fin.PENDING) == 0

        # Finish r2 so PENDING holds its blocks again, then reset_prefix_cache
        # (as pause_generation(mode="wait") does) must flush and succeed.
        mro2 = ModelRunnerOutput(
            req_ids=["r2"],
            sampled_token_ids=[[EOS_TOKEN_ID]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
        )
        sched.update_from_output(out2, mro2)
        assert len(defer_fin.PENDING) == 1
        assert sched.reset_prefix_cache() is True
        assert defer_fin.stats["reset"] == 1
        assert len(defer_fin.PENDING) == 0

    def test_attach_declines_disabled_non_multiproc_unsupported_sched_and_spinloop(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_IDLE_HOOKS", [])
        orig_free = Scheduler._free_request_blocks
        monkeypatch.setattr(Scheduler, "_free_request_blocks", orig_free)

        # 1. Flag unset or False -> no-op.
        for cfg in ({}, {DEFER_FIN_KEY: False}):
            eng_off = SimpleNamespace(
                vllm_config=SimpleNamespace(additional_config=cfg),
                model_executor=object.__new__(MultiprocExecutor),
                scheduler=SimpleNamespace(),
            )
            defer_fin.attach(eng_off)
            assert spin_wait._WAIT_HOOKS == []
            assert Scheduler._free_request_blocks is orig_free

        # 2. Non-MultiprocExecutor or Ray-backed MultiprocExecutor -> refused.
        for executor in (object(), object.__new__(RayExecutorV2)):
            eng_refused = SimpleNamespace(
                vllm_config=SimpleNamespace(additional_config={DEFER_FIN_KEY: True}),
                model_executor=executor,
                scheduler=SimpleNamespace(),
            )
            defer_fin.attach(eng_refused)
            assert spin_wait._WAIT_HOOKS == []
            assert Scheduler._free_request_blocks is orig_free

        # 3. Unsupported prefill schedulers (and subclasses) that check free
        # blocks before super().schedule().
        class _CustomSrptScheduler(SrptPrefillScheduler):
            pass

        for sched_cls in (
            SrptPrefillScheduler,
            PrefillWaveScheduler,
            _CustomSrptScheduler,
        ):
            eng_sched = SimpleNamespace(
                vllm_config=SimpleNamespace(additional_config={DEFER_FIN_KEY: True}),
                model_executor=object.__new__(MultiprocExecutor),
                scheduler=object.__new__(sched_cls),
            )
            defer_fin.attach(eng_sched)
            assert spin_wait._WAIT_HOOKS == []
            assert Scheduler._free_request_blocks is orig_free

        # 4. ensure_spin_wait_installed() returning False -> refused.
        monkeypatch.setattr(spin_wait, "ensure_spin_wait_installed", lambda: False)
        eng_spin = SimpleNamespace(
            vllm_config=SimpleNamespace(additional_config={DEFER_FIN_KEY: True}),
            model_executor=object.__new__(MultiprocExecutor),
            scheduler=SimpleNamespace(),
        )
        defer_fin.attach(eng_spin)
        assert spin_wait._WAIT_HOOKS == []
        assert spin_wait._READ_HOOKS == []
        assert spin_wait._IDLE_HOOKS == []
        assert Scheduler._free_request_blocks is orig_free

    def test_attach_multiproc_installs_hooks_idempotently_and_wraps_bound_methods(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(defer_fin, "PENDING", defer_fin.collections.deque())
        monkeypatch.setattr(defer_fin, "_PENDING_COUNTS", {})
        monkeypatch.setattr(defer_fin, "_ORIG", {})
        monkeypatch.setattr(defer_fin, "_state", {"in_update": 0, "seq": 0})
        monkeypatch.setattr(defer_fin, "stats", dict.fromkeys(defer_fin.stats, 0))
        monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_INIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_IDLE_HOOKS", [])
        monkeypatch.setattr(spin_wait, "ensure_spin_wait_installed", lambda: True)

        orig_free = Scheduler._free_request_blocks
        orig_update = Scheduler.update_from_output
        orig_sched = Scheduler.schedule
        orig_reset = Scheduler.reset_prefix_cache
        orig_alloc = KVCacheManager.allocate_slots
        monkeypatch.setattr(Scheduler, "_free_request_blocks", orig_free)
        monkeypatch.setattr(Scheduler, "update_from_output", orig_update)
        monkeypatch.setattr(Scheduler, "schedule", orig_sched)
        monkeypatch.setattr(Scheduler, "reset_prefix_cache", orig_reset)
        monkeypatch.setattr(KVCacheManager, "allocate_slots", orig_alloc)

        # Simulate abort_on_preemption / pd_prompt_tail capturing instance-bound
        # methods on scheduler before defer_fin.attach() runs.
        events: list[str] = []
        sched = SimpleNamespace(requests={})
        sched.update_from_output = lambda: events.append(
            f"in_update={defer_fin._state['in_update']}"
        )
        sched.reset_prefix_cache = lambda: events.append(
            f"pending={len(defer_fin.PENDING)}"
        )
        sched.schedule = lambda: events.append(
            f"seq={defer_fin._state['seq']},pending={len(defer_fin.PENDING)}"
        )

        eng = SimpleNamespace(
            vllm_config=SimpleNamespace(additional_config={DEFER_FIN_KEY: True}),
            model_executor=object.__new__(MultiprocExecutor),
            scheduler=sched,
        )
        defer_fin.patch_defer_fin()
        assert defer_fin.attach in spin_wait._INIT_HOOKS

        defer_fin.attach(eng)
        assert defer_fin._ORIG["free"] is orig_free
        patched_free = Scheduler._free_request_blocks
        patched_update = Scheduler.update_from_output
        patched_sched = Scheduler.schedule
        patched_reset = Scheduler.reset_prefix_cache
        patched_alloc = KVCacheManager.allocate_slots
        for fn in (
            patched_free,
            patched_update,
            patched_sched,
            patched_reset,
            patched_alloc,
        ):
            assert getattr(fn, defer_fin._PATCH_FLAG, False)
        assert defer_fin.note_wait in spin_wait._WAIT_HOOKS
        assert defer_fin.note_read in spin_wait._READ_HOOKS
        assert defer_fin._on_idle in spin_wait._IDLE_HOOKS

        # Second attach is idempotent (no stacked class or instance wrappers).
        wrapped_update = sched.update_from_output
        wrapped_reset = sched.reset_prefix_cache
        wrapped_sched = sched.schedule
        defer_fin.attach(eng)
        assert defer_fin._ORIG["free"] is orig_free
        assert Scheduler._free_request_blocks is patched_free
        assert Scheduler.update_from_output is patched_update
        assert Scheduler.schedule is patched_sched
        assert Scheduler.reset_prefix_cache is patched_reset
        assert KVCacheManager.allocate_slots is patched_alloc
        assert sched.update_from_output is wrapped_update
        assert sched.reset_prefix_cache is wrapped_reset
        assert sched.schedule is wrapped_sched

        # Instance-bound wrappers track in_update, flush on reset, and advance
        # seq / flush_due on schedule.
        sched.update_from_output()
        assert defer_fin._state["in_update"] == 0
        defer_fin.PENDING.append((sched, SimpleNamespace(request_id="r"), 0))
        monkeypatch.setitem(defer_fin._ORIG, "free", lambda _s, _r: None)
        sched.reset_prefix_cache()
        assert defer_fin.stats["reset"] == 1
        defer_fin.PENDING.append((sched, SimpleNamespace(request_id="r-re"), 0))
        sched.requests["r-re"] = object()
        sched.schedule()
        assert defer_fin._state["seq"] == 1
        assert defer_fin.stats["readded"] == 1
        assert events == ["in_update=1", "pending=0", "seq=1,pending=0"]
