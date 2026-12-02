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
"""``tpu_scheduler.hybrid_state_retention``: PrefixAwareScheduler keeps the
GDN state snapshots a later turn hits on, through the retention hooks of its
base (core/retention_scheduler.py)."""

import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core import (
    prefix_aware_scheduler,
    retention_scheduler,
)
from vllm_torchtpu.core.hybrid_retention import HybridStateRetention
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

# The engines that are not KV consumers: no KV transfer, a KV producer, and
# kv_both (an offloading connector on an aggregated engine).
ROLES = [None, "kv_producer", "kv_both"]


def _built(
    monkeypatch,
    role="kv_both",
    section=None,
    kv_cache_manager=None,
    num_gpu_blocks=8675,
    eagle_block_drop=False,
):
    """Runs PrefixAwareScheduler.__init__ over a stub base __init__ for an
    engine with KV role ``role``, with ``section`` as its tpu_scheduler
    options and a stand-in KV cache manager of ``num_gpu_blocks`` blocks.
    The connector is None: retention does not read it."""
    kv_transfer_config = (
        None
        if role is None
        else KVTransferConfig(kv_connector="TPURaidenConnector", kv_role=role)
    )

    def fake_init(self, *args, **kwargs):
        self.vllm_config = SimpleNamespace(
            kv_transfer_config=kv_transfer_config,
            additional_config=None if section is None else {"tpu_scheduler": section},
            scheduler_config=SimpleNamespace(max_num_seqs=8),
        )
        self.connector = None
        self.use_eagle_block_drop = eagle_block_drop
        if kv_cache_manager is None:
            self.kv_cache_manager = MagicMock()
            self.kv_cache_manager.block_pool.num_gpu_blocks = num_gpu_blocks
        else:
            self.kv_cache_manager = kv_cache_manager

    monkeypatch.setattr(AsyncScheduler, "__init__", fake_init)
    monkeypatch.setattr(PrefixAwareScheduler, "_enable_memo_xstep", lambda self: None)
    return PrefixAwareScheduler()


def _fake_retention(off_reason=None, enabled=None):
    built = []

    class FakeRetention:
        def __init__(self, kvm, max_pinned_blocks):
            built.append((kvm, max_pinned_blocks))
            self.enabled = off_reason is None if enabled is None else enabled
            self.off_reason = off_reason
            self.max_pinned_blocks = max_pinned_blocks

    return FakeRetention, built


# ---------------- building ----------------


@pytest.mark.parametrize("role", [*ROLES, "kv_consumer"])
def test_without_the_option_no_engine_builds_retention(monkeypatch, role):
    """A KV producer, for which ``retention_wanted`` holds, included: the
    pipeline chunk scheduler's rule does not apply to this scheduler."""
    fake, built = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    for section in (None, {"hybrid_state_retention": False}):
        s = _built(monkeypatch, role, section)
        assert s._retention is None
    assert built == []


@pytest.mark.parametrize("role", ROLES)
def test_the_option_builds_retention_off_a_kv_consumer(monkeypatch, role):
    fake, built = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    s = _built(monkeypatch, role, {"hybrid_state_retention": True})
    assert isinstance(s._retention, fake)
    assert built == [(s.kv_cache_manager, 360)]


def test_the_option_is_refused_on_a_kv_consumer(monkeypatch):
    fake, built = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    with pytest.raises(ValueError, match="hybrid_state_retention .*KV consumer"):
        _built(monkeypatch, "kv_consumer", {"hybrid_state_retention": True})
    assert built == []


@pytest.mark.parametrize(("num_gpu_blocks", "cap"), [(8675, 360), (1000, 50)])
def test_the_pins_are_capped_by_the_pool(monkeypatch, caplog, num_gpu_blocks, cap):
    """360 blocks, at most 5% of the pool, as the pipeline chunk scheduler
    caps them."""
    fake, built = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    with caplog.at_level("INFO"):
        _built(
            monkeypatch,
            "kv_both",
            {"hybrid_state_retention": True},
            num_gpu_blocks=num_gpu_blocks,
        )
    assert [b[1] for b in built] == [cap]
    assert f"hybrid state retention ACTIVE (max_pinned_blocks={cap})" in caplog.text


def test_a_pool_without_room_for_pins_refuses_the_option(monkeypatch):
    fake, built = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    with pytest.raises(ValueError, match="a pool of 19 blocks has no room"):
        _built(
            monkeypatch, "kv_both", {"hybrid_state_retention": True}, num_gpu_blocks=19
        )
    assert built == []


@pytest.mark.parametrize("eagle_block_drop", [False, True])
def test_retention_warns_under_eagle_block_drop(monkeypatch, caplog, eagle_block_drop):
    """Retention's boundaries assume MTP's EAGLE block drop is off; it runs
    with the drop on and says so."""
    fake, _ = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    with caplog.at_level("WARNING"):
        s = _built(
            monkeypatch,
            "kv_both",
            {"hybrid_state_retention": True},
            eagle_block_drop=eagle_block_drop,
        )
    assert isinstance(s._retention, fake)
    assert ("EAGLE block drop on" in caplog.text) is eagle_block_drop


def test_a_retention_that_fails_to_build_fails_engine_start(monkeypatch):
    def broken(kvm, max_pinned_blocks):
        raise AttributeError("single_type_managers")

    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", broken)
    with pytest.raises(AttributeError, match="single_type_managers"):
        _built(monkeypatch, "kv_both", {"hybrid_state_retention": True})


@pytest.mark.parametrize(
    ("off_reason", "why"),
    [
        ("no Mamba KV cache group", "no Mamba KV cache group"),
        ("prefix caching off", "prefix caching off"),
        (None, "a vLLM without the methods it hooks"),
    ],
)
def test_an_engine_that_cannot_keep_snapshots_refuses_the_option(
    monkeypatch, off_reason, why
):
    fake, built = _fake_retention(off_reason=off_reason, enabled=False)
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    with pytest.raises(
        ValueError, match=f"hybrid_state_retention .*this engine has {why}"
    ):
        _built(monkeypatch, "kv_both", {"hybrid_state_retention": True})
    assert len(built) == 1


# ---------------- the hooks ----------------


class _Retention:
    """Records the retention calls, clips every chunk at ``stop`` and raises
    from the call named ``fail``."""

    enabled = True

    def __init__(self, stop=None, fail=None, pinned=0):
        self.stop = stop
        self.fail = fail
        self.pinned = pinned
        self.calls: list[tuple] = []

    def _record(self, name, *args):
        self.calls.append((name, *args))
        if self.fail == name:
            raise RuntimeError(name)

    def pin_running(self, running):
        self._record("pin", tuple(r.request_id for r in running))

    def begin_step(self):
        self._record("begin")

    def prepare_prefill_split(self, request, start, num_new_tokens):
        self._record("prepare", request.request_id, start, num_new_tokens)

    def prefill_checkpoint_stops(self, request, start):
        self._record("stops", request.request_id, start)
        return [] if self.stop is None else [self.stop]

    def adjust_prefill_split(self, request, start, aligned):
        self._record("adjust", request.request_id, start, aligned)
        if self.stop is not None and start < self.stop < start + aligned:
            return self.stop - start
        return aligned

    def snapshot_attention_blocks(self, request):
        self._record("snapshot", request.request_id)
        return ["attn"]

    def on_request_freed(self, request, attn_blocks):
        self._record("freed", request.request_id, attn_blocks)

    def num_pinned_blocks(self):
        return self.pinned

    def shutdown(self):
        self._record("shutdown")


def _with_retention(monkeypatch, retention, role="kv_both", levers=False):
    fake, _ = _fake_retention()
    monkeypatch.setattr(prefix_aware_scheduler, "HybridStateRetention", fake)
    s = _built(
        monkeypatch,
        role,
        {"hybrid_state_retention": True, "prefix_aware_levers": levers},
    )
    s._retention = retention
    s.waiting = FCFSRequestQueue()
    s.kv_holding_waiting = FCFSRequestQueue()
    # No prefill checkpoint blocks: the backend writes no state inside a
    # chunk.
    s.mamba_has_prefill_checkpoint_blocks = False
    # vLLM frees at once.
    s.defer_block_free = False
    return s


def _decoding(request_id):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=100,
        num_computed_tokens=101,
        status=RequestStatus.RUNNING,
    )


@pytest.mark.parametrize("levers", [False, True])
def test_schedule_pins_the_running_requests_first(monkeypatch, levers):
    retention = _Retention()
    s = _with_retention(monkeypatch, retention, levers=levers)
    s.running = [_decoding("d")]
    s._inflight_prefills = set()
    seen = []

    def fake_schedule(self, *args, **kwargs):
        seen.append(list(retention.calls))
        return SimpleNamespace(scheduled_new_reqs=[])

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    s._waiting_loop_stop_reason = lambda out, waiting: "idle"
    s._record_step_telemetry = lambda out, waiting, stop: None
    s._last_sched_log_t = float("inf")
    s.schedule()
    assert seen == [[("pin", ("d",)), ("begin",)]]


def test_the_split_applies_the_retention_stops_after_the_mamba_alignment(
    monkeypatch,
):
    retention = _Retention(stop=1024)
    s = _with_retention(monkeypatch, retention)
    request = SimpleNamespace(request_id="r", num_computed_tokens=0)
    monkeypatch.setattr(Scheduler, "_mamba_block_aligned_split", lambda *a: 3840)
    assert s._mamba_block_aligned_split(request, 8192, 256) == 1024 - 256
    assert retention.calls == [
        ("prepare", "r", 256, 8192),
        ("adjust", "r", 256, 3840),
    ]


def test_the_split_starts_after_the_local_and_external_hits(monkeypatch):
    retention = _Retention(stop=4096)
    s = _with_retention(monkeypatch, retention)
    request = SimpleNamespace(request_id="r", num_computed_tokens=512)
    monkeypatch.setattr(Scheduler, "_mamba_block_aligned_split", lambda *a: 3840)
    # Starts at 512 computed + 1024 local + 2048 external tokens.
    assert s._mamba_block_aligned_split(request, 8192, 1024, 2048) == 4096 - 3584
    assert retention.calls == [
        ("prepare", "r", 3584, 8192),
        ("adjust", "r", 3584, 3840),
    ]


@pytest.mark.parametrize(
    ("checkpoint_blocks", "num_tokens", "written"),
    [
        # The chunk ends the prefill: the backend writes the state at the
        # last boundary less the dropped EAGLE block.
        (True, 635, 2304),
        # A chunk short of the prefill end writes nothing inside, though it
        # spans that boundary.
        (True, 512, 0),
        (False, 635, 0),
    ],
)
def test_where_the_backend_writes_the_state_inside_a_chunk(
    monkeypatch, checkpoint_blocks, num_tokens, written
):
    s = _with_retention(monkeypatch, _Retention())
    s.mamba_has_prefill_checkpoint_blocks = checkpoint_blocks
    s.hash_block_size = s.block_size = 256
    s.cache_config = SimpleNamespace(block_size=256)
    s.mamba_partial_cache_hit = False
    s.use_eagle_block_drop = True
    s.num_hash_lookahead_tokens = 0
    s.mamba_prefill_checkpoint_alignment = 256
    request = SimpleNamespace(num_prompt_tokens=2683, num_tokens=2683)
    assert s._in_chunk_checkpoint(request, 2048, num_tokens) == written


@pytest.mark.parametrize(("partial_hit", "written"), [(False, 2560), (True, 2688)])
def test_the_in_chunk_checkpoint_uses_the_scheduler_block_size(
    monkeypatch, partial_hit, written
):
    """vLLM's split runs with the scheduler block size where it differs from
    the physical one (the TPU patch); so does the in-chunk check. The
    checkpoint aligns to the scheduler block size, or to the hash block size
    with partial Mamba hits."""
    s = _with_retention(monkeypatch, _Retention())
    s.mamba_has_prefill_checkpoint_blocks = True
    s.hash_block_size = 128
    s.block_size = 256
    s.cache_config = SimpleNamespace(block_size=64)
    s.mamba_partial_cache_hit = partial_hit
    s.use_eagle_block_drop = False
    s.num_hash_lookahead_tokens = 0
    s.mamba_prefill_checkpoint_alignment = 128
    seen = []

    def valid(**kwargs):
        seen.append(kwargs["mamba_block_size"])
        return True

    monkeypatch.setattr(retention_scheduler, "is_mamba_prefill_checkpoint_valid", valid)
    # 2700 tokens: the last 256-token boundary is 2560, the last 128-token one
    # 2688.
    request = SimpleNamespace(num_prompt_tokens=2700, num_tokens=2700)
    assert s._in_chunk_checkpoint(request, 2048, 652) == written
    assert seen == [256]


def test_without_retention_the_split_is_vllms(monkeypatch):
    s = _built(monkeypatch, "kv_both")
    seen = []

    def base(self, request, num_new_tokens, local=0, external=0):
        seen.append((num_new_tokens, local, external))
        return 640

    monkeypatch.setattr(Scheduler, "_mamba_block_aligned_split", base)
    s._retention_split = lambda *a: pytest.fail("retention split")
    request = SimpleNamespace(request_id="r", num_computed_tokens=0)
    assert s._mamba_block_aligned_split(request, 8192, 128, 64) == 640
    assert seen == [(8192, 128, 64)]


def test_freeing_a_request_snapshots_its_attention_blocks_first(monkeypatch):
    """The snapshot reads the request's blocks, which vLLM's free drops."""
    retention = _Retention()
    s = _with_retention(monkeypatch, retention)
    request = SimpleNamespace(request_id="f")

    def base(self, req):
        retention.calls.append(("base", req.request_id))

    monkeypatch.setattr(Scheduler, "_free_request_blocks", base)
    s._free_request_blocks(request)
    assert retention.calls == [
        ("snapshot", "f"),
        ("base", "f"),
        ("freed", "f", ["attn"]),
    ]


def test_a_request_the_connector_still_holds_is_pinned(monkeypatch):
    retention = _Retention()
    s = _with_retention(monkeypatch, retention)
    request = SimpleNamespace(request_id="c")
    with patch.object(Scheduler, "_connector_finished", return_value=(True, None)):
        assert s._connector_finished(request) == (True, None)
    with patch.object(Scheduler, "_connector_finished", return_value=(False, None)):
        s._connector_finished(request)
    assert retention.calls == [("pin", ("c",))]


def test_the_free_block_count_counts_the_pinned_blocks(monkeypatch):
    s = _built(monkeypatch, "kv_both")
    s.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 10)
    )
    assert s._get_num_free_blocks() == 10
    s._decode_inflight_reserved_blocks = lambda: 0
    assert "pool_free=10 min_steps=" in s._admission_telemetry("x")
    s._retention = _Retention(pinned=5)
    assert s._get_num_free_blocks() == 15
    # The telemetry reports the pool's own count beside the pinned blocks.
    assert "pool_free=10 retention_pinned=5 " in s._admission_telemetry("x")


@pytest.mark.parametrize(
    "fail",
    [
        "pin",
        "begin",
        "prepare",
        "adjust",
        "stops",
        "in_chunk",
        "snapshot",
        "freed",
        "connector",
    ],
)
def test_a_failing_retention_call_turns_retention_off(monkeypatch, fail):
    """Any retention call that raises turns retention off with a shutdown,
    and the scheduler goes on with vLLM's own step: the split keeps vLLM's
    chunk and a freed request's blocks still go back to vLLM."""
    retention = _Retention(fail={"in_chunk": None, "connector": "pin"}.get(fail, fail))
    s = _with_retention(monkeypatch, retention)
    request = SimpleNamespace(request_id="r", num_computed_tokens=0)
    s.running = [request]
    freed = []
    monkeypatch.setattr(Scheduler, "_mamba_block_aligned_split", lambda *a: 2048)
    monkeypatch.setattr(
        Scheduler, "_free_request_blocks", lambda self, r: freed.append(r.request_id)
    )
    if fail == "in_chunk":

        def broken(*args):
            raise RuntimeError("in_chunk")

        s._in_chunk_checkpoint = broken
    elif fail == "stops":
        # The backend writes the state inside this chunk.
        s._in_chunk_checkpoint = lambda *a: 1024
    with patch.object(retention_scheduler.logger, "exception") as log:
        if fail in ("pin", "begin"):
            s._retention_begin_step()
        elif fail in ("snapshot", "freed"):
            s._free_request_blocks(request)
            assert freed == ["r"]
        elif fail == "connector":
            # A finished request the connector still holds is pinned.
            with patch.object(
                Scheduler, "_connector_finished", return_value=(True, None)
            ):
                assert s._connector_finished(request) == (True, None)
        else:
            assert s._mamba_block_aligned_split(request, 4096) == 2048
    assert s._retention is None
    assert retention.calls[-1] == ("shutdown",)
    # Its log line names this scheduler.
    assert log.call_args_list[0].args[1] == "PrefixAwareScheduler"


def test_a_failing_shutdown_leaves_the_scheduler_running(monkeypatch):
    """A shutdown that raises after a failure is logged; the blocks it pins
    stay pinned and scheduling goes on without retention."""
    retention = _Retention(fail="shutdown")
    s = _with_retention(monkeypatch, retention)
    with patch.object(retention_scheduler.logger, "exception") as log:
        s._retention_failed()
    assert s._retention is None
    assert retention.calls == [("shutdown",)]
    assert (
        "shutting hybrid state retention down failed" in log.call_args_list[1].args[0]
    )


# ---------------- on vLLM's own KV cache manager ----------------

_BS = 16


def _manager(
    num_blocks: int, mamba: bool = True, retention_interval: int | None = None
) -> KVCacheManager:
    groups = [
        KVCacheGroupSpec(
            ["full"],
            FullAttentionSpec(
                block_size=_BS, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        )
    ]
    if mamba:
        spec = MambaSpec(
            block_size=_BS,
            shapes=(1, 1),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
        )
        groups.append(KVCacheGroupSpec(["mamba"], spec))
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        config,
        max_model_len=4096,
        scheduler_block_size=_BS,
        hash_block_size=_BS,
        enable_caching=True,
    )


def _request(request_id: str, token_ids) -> Request:
    init_none_hash(sha256)
    params = SamplingParams(max_tokens=64)
    params.update_from_generation_config({}, eos_token_id=100_000)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(token_ids),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(_BS, sha256),
    )


def _engine(monkeypatch, kvm, section):
    s = _built(monkeypatch, "kv_both", section, kv_cache_manager=kvm)
    s.waiting = FCFSRequestQueue()
    s.kv_holding_waiting = FCFSRequestQueue()
    s.running = []
    s.defer_block_free = False
    s.deferred_frees = deque()
    s.sched_step_seq = s.processed_step_seq = 0
    return s


def _run_turn(s, kvm, request_id, prompt, decode_tokens, defer=False):
    """Prefills ``prompt`` in block-aligned chunks, decodes with a
    ``schedule()`` call per step (which pins the running requests'
    snapshots), then finishes the request and frees it through the
    scheduler. Returns the boundary state block.

    With ``defer``, the finish lands as under async scheduling with a KV
    consumer connector: the next step is in flight, so vLLM defers the free
    until that step's output is processed (``_drain_deferred_frees``)."""
    req = _request(request_id, prompt)
    boundary = (len(prompt) // _BS) * _BS
    for chunk in (boundary, len(prompt) - boundary):
        kvm.new_step_starts()
        assert kvm.allocate_slots(req, chunk) is not None
        req.num_computed_tokens += chunk
    mamba_blocks = kvm.coordinator.single_type_managers[1].req_to_blocks[request_id]
    state = mamba_blocks[boundary // _BS - 1]
    s.running = [req]
    for i in range(decode_tokens):
        req.append_output_token_ids(5000 + i)
        kvm.new_step_starts()
        assert kvm.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
        s.schedule()
    s.running = []
    req.status = RequestStatus.FINISHED_STOPPED
    if not defer:
        s._free_request_blocks(req)
        return state
    s.defer_block_free = True
    s.sched_step_seq = req.last_sched_seq = 1
    s._free_request_blocks(req)
    assert len(s.deferred_frees) == 1
    s.processed_step_seq = 1
    s._drain_deferred_frees()
    assert not s.deferred_frees
    return state


def _evict_one_and_look_up(kvm, prompt):
    """Allocates every free block up to the first one holding a cached
    prefix, frees them, and looks up a request that shares ``prompt``.
    Returns the evicted block and the hit length."""
    pool = kvm.block_pool
    queue = pool.free_block_queue
    block, position = queue.fake_free_list_head.next_free_block, 0
    while block.block_hash is None:
        block, position = block.next_free_block, position + 1
    pool.free_blocks(pool.get_new_blocks(position + 1))
    kvm.new_step_starts()
    nxt = _request("next", prompt + list(range(7000, 7020)))
    return block, kvm.get_computed_blocks(nxt)[1]


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("on", [False, True])
def test_on_a_kv_both_engine_the_next_turn_hits_the_kept_state(monkeypatch, on, defer):
    """Allocation pressure evicts the released boundary state first without
    the option; with it the state stays pinned, the next turn hits it, and
    the pinned block counts as free."""
    monkeypatch.setattr(AsyncScheduler, "schedule", lambda self, *a, **k: None)
    kvm = _manager(48)
    s = _engine(monkeypatch, kvm, {"hybrid_state_retention": on})
    assert isinstance(s._retention, HybridStateRetention) is on
    prompt = list(range(1000, 1088))
    state = _run_turn(s, kvm, "turn0", prompt, decode_tokens=40, defer=defer)
    victim, hit = _evict_one_and_look_up(kvm, prompt)
    pool_free = kvm.block_pool.get_num_free_blocks()
    if on:
        assert victim is not state and hit == 80
        assert s._retention is not None and s._retention.num_pinned_blocks() == 1
        assert s._get_num_free_blocks() == pool_free + 1
    else:
        assert victim is state and hit == 0
        assert s._get_num_free_blocks() == pool_free


@pytest.mark.parametrize("defer", [False, True])
def test_a_state_the_request_still_holds_at_finish_is_kept(monkeypatch, defer):
    """A request that finishes right after its prefill still holds its
    boundary state when it is freed. When vLLM frees at once, the retention
    keeps that state and allocation pressure takes another block first. When
    vLLM defers the free, the retention reads the request while it still
    holds the state, and keeps nothing (the measured behaviour)."""
    monkeypatch.setattr(AsyncScheduler, "schedule", lambda self, *a, **k: None)
    kvm = _manager(48)
    s = _engine(monkeypatch, kvm, {"hybrid_state_retention": True})
    prompt = list(range(1000, 1088))
    state = _run_turn(s, kvm, "turn0", prompt, decode_tokens=0, defer=defer)
    assert s._retention.num_pinned_blocks() == (0 if defer else 1)
    victim, _ = _evict_one_and_look_up(kvm, prompt)
    assert (victim is state) is defer


@pytest.mark.parametrize("defer", [False, True])
def test_the_decode_output_blocks_are_demoted_after_the_free(monkeypatch, defer):
    """With vLLM's sparse Mamba retention (interval 0), the retention moves
    the request's decode-output blocks to the head of the free queue, so
    they are evicted first. When vLLM defers the free, they are still held
    when the retention reads the request, and vLLM's drain returns them in
    its own order (the measured behaviour)."""
    monkeypatch.setattr(AsyncScheduler, "schedule", lambda self, *a, **k: None)
    kvm = _manager(48, retention_interval=0)
    s = _engine(monkeypatch, kvm, {"hybrid_state_retention": True})
    prompt = list(range(1000, 1088))
    req_blocks = kvm.coordinator.single_type_managers[0].req_to_blocks
    original_free = s._free_request_blocks
    attn: list = []

    def free(request):
        attn.extend(req_blocks[request.request_id])
        return original_free(request)

    s._free_request_blocks = free
    _run_turn(s, kvm, "turn0", prompt, decode_tokens=40, defer=defer)
    # The full blocks past the prompt's last block.
    decode_blocks = [b for b in attn[-(-len(prompt) // _BS) :] if b.block_hash]
    assert len(decode_blocks) == 2
    assert s._retention._n_demoted_blocks == (0 if defer else 2)
    head = kvm.block_pool.free_block_queue.fake_free_list_head.next_free_block
    at_head = {id(head), id(head.next_free_block)} == {id(b) for b in decode_blocks}
    assert at_head is not defer


def test_a_model_without_a_mamba_group_refuses_the_option(monkeypatch):
    with pytest.raises(ValueError, match="this engine has no Mamba KV cache group"):
        _engine(
            monkeypatch, _manager(48, mamba=False), {"hybrid_state_retention": True}
        )


# ---------------- on vLLM's own scheduler ----------------

_CKPT_BS = 256


def _real_scheduler(
    tmp_path,
    monkeypatch,
    retention: bool,
    checkpoint_blocks: int,
    eagle_block_drop: bool = False,
    retention_interval: int | None = None,
):
    """A PrefixAwareScheduler over vLLM's own scheduler and KV cache manager
    with a Mamba "align" group of ``checkpoint_blocks`` prefill checkpoint
    blocks (the backend then writes the prompt's last boundary state inside
    the final chunk). The tiny model stands in for a hybrid model.
    ``eagle_block_drop`` runs the KV cache manager and the split as with an
    MTP drafter."""
    if eagle_block_drop:
        init = KVCacheManager.__init__
        monkeypatch.setattr(
            KVCacheManager,
            "__init__",
            lambda self, *a, **k: init(self, *a, **{**k, "use_eagle": True}),
        )
    model = tmp_path / "tiny-opt"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "ffn_dim": 128,
                "max_position_embeddings": 32768,
                "vocab_size": 50272,
                "torch_dtype": "float16",
                "word_embed_proj_dim": 64,
                "do_layer_norm_before": True,
            }
        )
    )
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            max_model_len=32768,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model=str(model), dtype="float16", seed=42, skip_tokenizer_init=True
        ),
        cache_config=CacheConfig(
            block_size=_CKPT_BS,
            gpu_memory_utilization=0.9,
            enable_prefix_caching=True,
            mamba_cache_mode="align",
        ),
        device_config=DeviceConfig("cpu"),
        additional_config={"tpu_scheduler": {"hybrid_state_retention": retention}},
    )
    num_blocks = 400
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    groups = [
        KVCacheGroupSpec(
            ["full"],
            FullAttentionSpec(
                block_size=_CKPT_BS, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        ),
        KVCacheGroupSpec(
            ["mamba"],
            MambaSpec(
                block_size=_CKPT_BS,
                shapes=(1, 1),
                dtypes=(torch.float32,),
                mamba_cache_mode="align",
                num_prefill_checkpoint_blocks=checkpoint_blocks,
                prefill_checkpoint_alignment=_CKPT_BS if checkpoint_blocks else None,
            ),
        ),
    ]
    s = PrefixAwareScheduler(
        vllm_config=vllm_config,
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            prefix_cache_retention_interval=retention_interval,
        ),
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=_CKPT_BS,
        log_stats=True,
    )
    assert s.mamba_has_prefill_checkpoint_blocks is bool(checkpoint_blocks)
    assert (s._retention is not None) is retention
    if eagle_block_drop:
        s.use_eagle_block_drop = True
    return s


def _turn_chunks(s, request_id: str, prompt: list[int]) -> list[int]:
    """Runs a request from admission to finish (4 output tokens) and returns
    its prefill chunks."""
    init_none_hash(sha256)
    s.add_request(
        Request(
            request_id=request_id,
            prompt_token_ids=prompt,
            sampling_params=SamplingParams(max_tokens=4, ignore_eos=True),
            pooling_params=None,
            block_hasher=get_request_block_hasher(_CKPT_BS, sha256),
        )
    )
    chunks = []
    while request_id in s.requests:
        request = s.requests[request_id]
        prefilling = request.num_computed_tokens < request.num_prompt_tokens
        out = s.schedule()
        ids = list(out.num_scheduled_tokens)
        if prefilling:
            chunks.append(out.num_scheduled_tokens.get(request_id, 0))
        s.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=ids,
                req_id_to_index={rid: i for i, rid in enumerate(ids)},
                sampled_token_ids=[
                    [] if s.requests[rid].is_prefill_chunk else [0] for rid in ids
                ],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=None,
            ),
        )
    return chunks


@pytest.mark.parametrize(
    ("retention", "checkpoint_blocks", "turn0", "turn1"),
    [
        # The backend writes the boundary state inside the final chunk: a warm
        # turn prefills in one chunk with retention as without it. The cold
        # turn still stops at its fork junction (8 blocks - 1).
        (False, 1, [2148], [635]),
        (True, 1, [1792, 356], [635]),
        # Without checkpoint blocks the chunk ends at the boundary either way.
        (False, 0, [2048, 100], [512, 123]),
        (True, 0, [1792, 256, 100], [512, 123]),
    ],
)
def test_a_warm_turn_is_not_split_where_the_backend_writes_the_state(
    tmp_path, monkeypatch, retention, checkpoint_blocks, turn0, turn1
):
    s = _real_scheduler(tmp_path, monkeypatch, retention, checkpoint_blocks)
    prompt = list(range(1, 2149))
    assert _turn_chunks(s, "turn0", prompt) == turn0
    # The next turn hits the 2048-token boundary and has 635 tokens to go;
    # its last boundary is 2560.
    nxt = prompt[:2048] + list(range(9000, 9635))
    assert _turn_chunks(s, "turn1", nxt) == turn1
    if retention:
        # The retention keeps the boundary state the backend wrote.
        kept = {e.req_id: e.hit for e in s._retention._conv_lru.values()}
        assert kept == {"turn0": 2048, "turn1": 2560}


@pytest.mark.parametrize("retention", [False, True])
def test_with_eagle_block_drop_a_warm_turn_is_not_split(
    tmp_path, monkeypatch, retention
):
    """With MTP's EAGLE block drop the backend writes the state a block below
    the retention's full boundary. The warm turn still prefills in one chunk,
    and the retention keeps the state written there."""
    s = _real_scheduler(
        tmp_path,
        monkeypatch,
        retention,
        checkpoint_blocks=1,
        eagle_block_drop=True,
        retention_interval=0,
    )
    prompt = list(range(1, 2401))
    _turn_chunks(s, "turn0", prompt)
    # 2683 tokens hitting 2048: the backend writes the state at 2304, a
    # block below the 2560 boundary.
    nxt = prompt[:2304] + list(range(9000, 9379))
    assert _turn_chunks(s, "turn1", nxt) == [635]
    if retention:
        kept = {e.req_id: e.hit for e in s._retention._conv_lru.values()}
        assert kept["turn1"] == 2304
