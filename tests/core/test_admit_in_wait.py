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
"""CPU unit tests for wait-overlapped async remote-KV admissions."""

from __future__ import annotations

import collections
import queue
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.additional_config_flags import ADMIT_IN_WAIT_KEY
from vllm_torchtpu.core import admit_in_wait, spin_wait
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)

BLOCK_SIZE = 16
EOS_TOKEN_ID = 127


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-llama-admit-in-wait")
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


class _StubAsyncConnector:
    supports_divergent_local_hybrid_hits = False

    def __init__(self, ext_tokens: int = 32) -> None:
        self.ext_tokens = ext_tokens
        self.updated: list[tuple[str, int]] = []

    def on_new_request(self, req):
        return None

    def get_num_new_matched_tokens(self, req, local_tokens):
        return self.ext_tokens, True

    def get_loaded_kv_cache_group_ids(self, req):
        return (0,)

    def update_state_after_alloc(self, req, blocks, ext_tokens):
        self.updated.append((req.request_id, ext_tokens))

    def get_external_cache_hit_sources(self, req, hits):
        return None

    def build_connector_meta(self, scheduler_output):
        return None

    def get_finished_count(self):
        return None

    def get_block_ids_with_load_errors(self):
        return set()

    def take_events(self):
        return []


def _create_real_kv_consumer_scheduler(model: str, num_blocks: int = 16) -> Scheduler:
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
        additional_config={ADMIT_IN_WAIT_KEY: True},
    )
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="ExampleConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"shared_storage_path": model},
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
    sched = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    sched.connector = _StubAsyncConnector(ext_tokens=32)
    return sched


def _init_test_none_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    init_none_hash(sha256)


def _make_remote_req(req_id: str, num_tokens: int = 32) -> Request:
    sampling_params = SamplingParams(ignore_eos=True, max_tokens=8)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    req = Request(
        request_id=req_id,
        prompt_token_ids=[1] * num_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
    )
    req.kv_transfer_params = {"do_remote_prefill": True}
    return req


class TestAdmitInWait:
    def test_vllm_scheduler_fingerprints_match(self):
        assert admit_in_wait.check_fingerprints() == []

    def test_real_scheduler_step_window_and_deferred_inputs_ordering(
        self, tiny_model: str, monkeypatch: pytest.MonkeyPatch
    ):
        _init_test_none_hash(monkeypatch)
        monkeypatch.setattr(
            admit_in_wait,
            "_state",
            {
                "engine": None,
                "limit": 4,
                "seq": 1,
                "window_n": 0,
                "stalled_seq": -1,
                "in_sched": False,
                "busy": False,
            },
        )
        monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_WAIT_HOOK_OPTS", {})
        monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_in_spin_wait", False)

        now_ns = [1_000_000_000]
        monkeypatch.setattr(spin_wait.time, "monotonic_ns", lambda: now_ns[0])

        sched = _create_real_kv_consumer_scheduler(tiny_model)
        iq: queue.Queue = queue.Queue()
        req1 = _make_remote_req("r1")
        req2 = _make_remote_req("r2")
        iq.put((EngineCoreRequestType.ADD, req1))
        iq.put((EngineCoreRequestType.ADD, req2))
        deferred: collections.deque = collections.deque(
            [(EngineCoreRequestType.UTILITY, ("call-1", "reset_prefix_cache", (), {}))]
        )
        engine = SimpleNamespace(
            scheduler=sched,
            input_queue=iq,
            _deferred_inputs=deferred,
            model_executor=object.__new__(MultiprocExecutor),
            _handle_client_request=lambda _t, r: sched.add_request(r),
        )
        assert admit_in_wait.engage_reason(engine) is None
        admit_in_wait._state["engine"] = engine
        spin_wait.register_wait_hooks(
            on_wait=admit_in_wait.step_window,
            min_wait_ns=admit_in_wait.OPEN_AFTER_NS,
            spin_only=True,
        )

        # Non-empty _deferred_inputs prevents pulling ADD ahead of UTILITY.
        admit_in_wait.step_window()
        assert iq.qsize() == 2
        assert req1.status == RequestStatus.WAITING

        # Once _deferred_inputs drains, waits outside spin_until_readable
        # (e.g. UTILITY collective_rpc) must NOT pull or admit ADD.
        deferred.clear()
        cond = SimpleNamespace()
        spin_wait._dispatch_wait_hooks(cond)
        now_ns[0] += admit_in_wait.OPEN_AFTER_NS + 10_000
        spin_wait._dispatch_wait_hooks(cond)
        assert iq.qsize() == 2
        assert req1.status == RequestStatus.WAITING

        # Inside spin_until_readable, pre-deadline waits do NOT admit yet.
        monkeypatch.setattr(spin_wait, "_in_spin_wait", True)
        spin_wait._dispatch_wait_hooks(cond)
        now_ns[0] += admit_in_wait.OPEN_AFTER_NS - 1
        spin_wait._dispatch_wait_hooks(cond)
        assert iq.qsize() == 2
        assert req1.status == RequestStatus.WAITING

        # After OPEN_AFTER_NS inside spin_until_readable, admits r1 then r2
        # while r1 sits in kv_holding_waiting.
        now_ns[0] += 10_000
        spin_wait._dispatch_wait_hooks(cond)
        assert iq.qsize() == 1
        assert req1.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        spin_wait._dispatch_wait_hooks(cond)
        assert iq.empty()
        assert req2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert sched.connector.updated == [("r1", 32), ("r2", 32)]
        assert not sched.waiting
        assert {req1, req2} <= sched.deferred_waiting
        assert list(sched.kv_holding_waiting) == [req1, req2]

        # Real Scheduler.schedule() handles both pre-admitted requests cleanly.
        sched_out = sched.schedule()
        assert sched_out.total_num_scheduled_tokens == 0
        assert list(sched.kv_holding_waiting) == [req1, req2]

        spin_wait._dispatch_read_hooks(cond)
        assert getattr(cond, spin_wait._WAIT_START) == 0

    def test_admit_one_reserves_running_decode_headroom(
        self, tiny_model: str, monkeypatch: pytest.MonkeyPatch
    ):
        _init_test_none_hash(monkeypatch)
        # 7 blocks total (1 null + 6 usable): req1 takes 2 blocks (4 free remain).
        sched = _create_real_kv_consumer_scheduler(tiny_model, num_blocks=7)
        req1 = _make_remote_req("r1", num_tokens=32)
        req2 = _make_remote_req("r2", num_tokens=32)
        sched.add_request(req1)
        sched.add_request(req2)

        assert admit_in_wait.admit_one(sched, req1, sched.waiting) is True
        assert req1.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        # 3 running decode requests (1 block headroom each) need 3 blocks out of
        # 4 free -> admitting a 2-block arrival must back out rather than
        # triggering preemption on the next schedule().
        running_reqs = [_make_remote_req(f"run-{i}", num_tokens=16) for i in range(3)]
        sched.running.extend(running_reqs)
        assert admit_in_wait.admit_one(sched, req2, sched.waiting) is False
        assert req2.status == RequestStatus.WAITING

        # 2 running requests already counted in _inflight_prefills (1 remaining
        # block each = 2 reserved) must NOT be double-counted (+2 would exceed 4).
        sched.running[:] = running_reqs[:2]
        sched._inflight_prefills.update(running_reqs[:2])
        assert admit_in_wait.admit_one(sched, req2, sched.waiting) is True
        assert req2.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    def test_pull_add_window_cap_stall_backout_and_partial_tail(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        q: queue.Queue = queue.Queue()
        q.put((EngineCoreRequestType.ABORT, ["r1"]))
        q.put((EngineCoreRequestType.ADD, "r2"))
        assert admit_in_wait.pull_add(q) is None
        assert q.get_nowait()[0] == EngineCoreRequestType.ABORT
        assert admit_in_wait.pull_add(q) == (EngineCoreRequestType.ADD, "r2")

        class _Q:
            def __init__(self, items):
                self.items = collections.deque(items)

            def pop_request(self):
                return self.items.popleft()

            def add_request(self, r):
                self.items.append(r)

        truncs: list[int] = []
        alloc_local_tokens: list[int] = []
        alloc_computed_blocks: list[object] = []

        class _KVM:
            coordinator = SimpleNamespace(
                single_type_managers=[SimpleNamespace(block_size=16)]
            )

            def truncate_computed_blocks(self, blocks, aligned):
                truncs.append(aligned)
                return blocks[:1]

            def allocate_slots(self, *a, **kw):
                alloc_local_tokens.append(kw["num_new_computed_tokens"])
                alloc_computed_blocks.append(kw["new_computed_blocks"])
                return ["b"]

            def get_blocks(self, _rid):
                return ["b"]

            def record_prefix_cache_stats(self, _r, _n):
                return None

        class _Req:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        req = _Req(
            request_id="pt",
            num_tokens=64,
            num_prompt_tokens=64,
            num_computed_tokens=0,
            num_preemptions=0,
            shared_prefix_boundary=7,
            skip_reading_external_kv=False,
            prefill_stats=None,
            status=RequestStatus.WAITING,
        )
        sched = SimpleNamespace(
            waiting=_Q([req]),
            kv_holding_waiting=_Q([]),
            deferred_waiting=set(),
            running=[],
            _inflight_prefills={},
            block_size=16,
            num_spec_tokens=0,
            num_lookahead_tokens=0,
            _spec_decode_step_blocks=0,
            _inflight_prefill_reserved_blocks=lambda: 0,
            scheduler_reserve_full_isl=False,
            kv_cache_manager=_KVM(),
            connector=_StubAsyncConnector(ext_tokens=4),
            connector_prefix_cache_stats=None,
            _get_local_prefix_cache_hit=lambda r, m=None: (["b0", "b1"], 20, 20, False),
            _reserve_parked=lambda r: None,
            _set_kv_fetch_stage=lambda r, s: None,
        )
        # ext_tokens=4 <= partial_tail=4 -> backs out and restores boundary=7.
        assert admit_in_wait.admit_one(sched, req, sched.waiting) is False
        assert req.shared_prefix_boundary == 7
        assert truncs == []

        # ext_tokens=44 > partial_tail=4 -> truncates to block_aligned=16.
        sched.connector.ext_tokens = 44
        assert admit_in_wait.admit_one(sched, req, sched.waiting) is True
        assert truncs == [16]
        assert alloc_local_tokens == [16]
        assert alloc_computed_blocks == [["b0"]]
        assert req.num_computed_tokens == 60
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert sched.connector.updated == [("pt", 44)]

        # Window cap and stalled_seq throttling in step_window().
        monkeypatch.setattr(
            admit_in_wait,
            "_state",
            {
                "engine": None,
                "limit": 1,
                "seq": 3,
                "window_n": 1,
                "stalled_seq": -1,
                "in_sched": False,
                "busy": False,
            },
        )
        called: list[str] = []
        bad_req = SimpleNamespace(status=RequestStatus.RUNNING)
        fake_q = SimpleNamespace(peek_request=lambda: bad_req)
        eng = SimpleNamespace(
            scheduler=SimpleNamespace(
                _next_waiting_queue=lambda _f=True: (called.append("q") or fake_q)
            )
        )
        admit_in_wait._state["engine"] = eng
        admit_in_wait.step_window()  # blocked by window_n >= limit
        assert called == []

        admit_in_wait._state["window_n"] = 0
        admit_in_wait.step_window()  # bad_req ineligible -> sets stalled_seq=3
        assert admit_in_wait._state["stalled_seq"] == 3
        admit_in_wait.step_window()  # throttled by stalled_seq == seq
        assert len(called) == 1

    @pytest.mark.parametrize(
        ("override", "expected"),
        [
            ({"req_status": RequestStatus.RUNNING}, "status"),
            ({"num_computed_tokens": 4}, "not_fresh"),
            ({"resumable": True}, "kind"),
            ({"skip_reading_external_kv": True}, "stale_or_skip"),
            ({"kv_transfer_params": None}, "no_remote_load"),
            ({"req_to_blocks": {"r": [1]}}, "holds_blocks"),
            ({"pause_state": PauseState.PAUSED_ALL}, "paused"),
            ({"admits_inflight": False}, "inflight_load_cap"),
            ({"running_len": 4}, "no_slot"),
            ({"max_num_scheduled_tokens": 1, "running_len": 1}, "no_budget"),
        ],
    )
    def test_ineligible_branches(self, override, expected):
        req = SimpleNamespace(
            request_id="r",
            status=override.get("req_status", RequestStatus.WAITING),
            num_computed_tokens=override.get("num_computed_tokens", 0),
            num_preemptions=0,
            resumable=override.get("resumable", False),
            has_encoder_inputs=False,
            lora_request=None,
            use_structured_output=False,
            pooling_params=None,
            num_stale_output_tokens=0,
            skip_reading_external_kv=override.get("skip_reading_external_kv", False),
            kv_transfer_params=override.get(
                "kv_transfer_params", {"do_remote_prefill": True}
            ),
        )
        sched = SimpleNamespace(
            kv_cache_manager=SimpleNamespace(
                coordinator=SimpleNamespace(
                    single_type_managers=[
                        SimpleNamespace(req_to_blocks=override.get("req_to_blocks", {}))
                    ]
                )
            ),
            pause_state=override.get("pause_state", PauseState.UNPAUSED),
            _admits_inflight_kv_load=lambda: override.get("admits_inflight", True),
            running=[object()] * override.get("running_len", 0),
            num_waiting_for_streaming_input=0,
            max_num_active_reqs=4,
            vllm_config=SimpleNamespace(speculative_config=None),
            num_spec_tokens=0,
            max_num_scheduled_tokens=override.get("max_num_scheduled_tokens", 1024),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
        )
        assert admit_in_wait.ineligible(sched, req) == expected

    def test_engage_reason_and_attach_paths(
        self, tiny_model: str, monkeypatch: pytest.MonkeyPatch
    ):
        _init_test_none_hash(monkeypatch)

        eng_uni = SimpleNamespace(scheduler=None, model_executor=object())
        why = admit_in_wait.engage_reason(eng_uni)
        assert why is not None and "MultiprocExecutor" in why

        # RayExecutorV2 subclasses MultiprocExecutor with uses_ray=True -> refused.
        ray_exec = object.__new__(MultiprocExecutor)
        ray_exec.uses_ray = True
        eng_ray = SimpleNamespace(scheduler=None, model_executor=ray_exec)
        why_ray = admit_in_wait.engage_reason(eng_ray)
        assert why_ray is not None and "MultiprocExecutor" in why_ray

        sched = _create_real_kv_consumer_scheduler(tiny_model)
        eng = SimpleNamespace(
            vllm_config=sched.vllm_config,
            scheduler=sched,
            input_queue=queue.Queue(),
            model_executor=object.__new__(MultiprocExecutor),
        )

        # Instance-bound Scheduler.schedule override -> refused.
        sched.schedule = lambda: None  # type: ignore[method-assign]
        why_inst = admit_in_wait.engage_reason(eng)
        assert why_inst is not None and "overrides Scheduler.schedule" in why_inst
        del sched.__dict__["schedule"]

        # OffloadingConnector (direct and nested under TPUMultiConnector) -> refused.
        orig_conn = sched.connector
        offload_conn = object.__new__(OffloadingConnector)
        sched.connector = offload_conn
        assert admit_in_wait.engage_reason(eng) == "OffloadingConnector enabled"
        multi_conn = object.__new__(TPUMultiConnector)
        multi_conn._connectors = [orig_conn, offload_conn]
        sched.connector = multi_conn
        assert admit_in_wait.engage_reason(eng) == "OffloadingConnector enabled"
        multi_conn._connectors = [orig_conn]
        assert admit_in_wait.engage_reason(eng) is None
        sched.connector = orig_conn

        # cache_aware_window != 0 -> refused.
        sched.cache_aware_window = 4
        assert admit_in_wait.engage_reason(eng) == "cache-aware waiting reorder enabled"
        sched.cache_aware_window = 0

        sched.defer_async_loads = True
        assert admit_in_wait.engage_reason(eng) == "deferred async KV loads enabled"
        sched.defer_async_loads = False
        sched.policy = SchedulingPolicy.PRIORITY
        assert admit_in_wait.engage_reason(eng) == "scheduling policy is not FCFS"
        sched.policy = SchedulingPolicy.FCFS
        eng.input_queue = None
        assert admit_in_wait.engage_reason(eng) == "no input queue"
        eng.input_queue = queue.Queue()
        assert admit_in_wait.engage_reason(eng) is None

        # Test patch_admit_in_wait() and attach() branches on real Scheduler.
        monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_WAIT_HOOK_OPTS", {})
        monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_INIT_HOOKS", [])
        monkeypatch.setattr(Scheduler, "schedule", Scheduler.schedule)
        monkeypatch.setattr(admit_in_wait, "_state", dict(admit_in_wait._state))

        admit_in_wait.patch_admit_in_wait()
        assert admit_in_wait.attach in spin_wait._INIT_HOOKS

        # Flag off -> no-op.
        eng_off = SimpleNamespace(
            vllm_config=SimpleNamespace(additional_config={ADMIT_IN_WAIT_KEY: False})
        )
        admit_in_wait.attach(eng_off)
        assert spin_wait._WAIT_HOOKS == []

        # Fingerprint mismatch -> refused.
        monkeypatch.setattr(
            admit_in_wait, "check_fingerprints", lambda: ["Scheduler.schedule"]
        )
        admit_in_wait.attach(eng)
        assert spin_wait._WAIT_HOOKS == []
        monkeypatch.setattr(admit_in_wait, "check_fingerprints", lambda: [])

        # Spin SHA mismatch -> ensure_spin_wait_installed(require_spin=True)
        # returns False and attach() leaves step_window out of _WAIT_HOOKS.
        def modified_spin(self, pending, deadline):
            return None

        monkeypatch.setattr(
            shm_broadcast.MessageQueue, "spin_until_readable", modified_spin
        )
        monkeypatch.setattr(
            shm_broadcast.SpinCondition, "wait", shm_broadcast.SpinCondition.wait
        )
        monkeypatch.setattr(
            shm_broadcast.SpinCondition,
            "record_read",
            shm_broadcast.SpinCondition.record_read,
        )
        admit_in_wait.attach(eng)
        assert admit_in_wait.step_window not in spin_wait._WAIT_HOOKS

        # ensure_spin_wait_installed() False -> refused.
        monkeypatch.setattr(
            spin_wait, "ensure_spin_wait_installed", lambda **_kw: False
        )
        admit_in_wait.attach(eng)
        assert spin_wait._WAIT_HOOKS == []

        # Engaged on real Scheduler with spin_only=True and min_wait_ns=OPEN_AFTER_NS.
        monkeypatch.setattr(spin_wait, "ensure_spin_wait_installed", lambda **_kw: True)
        admit_in_wait.attach(eng)
        assert admit_in_wait.step_window in spin_wait._WAIT_HOOKS
        assert spin_wait._WAIT_HOOK_OPTS[admit_in_wait.step_window] == (
            admit_in_wait.OPEN_AFTER_NS,
            True,
        )
        assert getattr(Scheduler.schedule, admit_in_wait._PATCH_FLAG, False)
        assert admit_in_wait._state["engine"] is eng

    def test_schedule_wrapper_resets_window_state(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(
            admit_in_wait,
            "_state",
            {
                "engine": None,
                "limit": 8,
                "seq": 5,
                "window_n": 8,
                "stalled_seq": 5,
                "in_sched": False,
                "busy": False,
            },
        )
        state_during_schedule = []

        class _Sched:
            def schedule(self):
                state_during_schedule.append(dict(admit_in_wait._state))
                return "out"

        _Sched.schedule = admit_in_wait.make_schedule(_Sched.schedule)
        s = _Sched()

        assert s.schedule() == "out"
        assert len(state_during_schedule) == 1
        assert state_during_schedule[0]["in_sched"] is True
        assert state_during_schedule[0]["window_n"] == 0
        assert state_during_schedule[0]["seq"] == 6
        assert admit_in_wait._state["in_sched"] is False
