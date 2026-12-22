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

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import RequestStatus

from tests.scheduler_test_utils import (
    _build_real_scheduler,
    _local_model_config,
    _make_real_request,
)
from vllm_torchtpu.core.pp_chunk_scheduler import (
    TpuPipelineChunkScheduler,
    is_chunk_scheduler,
)
from vllm_torchtpu.core.prefix_aware_scheduler import (
    PrefixAwarePipelineChunkScheduler,
    PrefixAwareScheduler,
)


def _make_request(
    request_id: str,
    num_tokens: int = 1000,
    arrival_time: float = 0.0,
    num_preemptions: int = 0,
    num_computed_tokens: int = 0,
    skip_reading_prefix_cache: bool = False,
    prefix_cache_hit_limit: int | None = None,
) -> SimpleNamespace:
    request = SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        arrival_time=arrival_time,
        num_preemptions=num_preemptions,
        num_computed_tokens=num_computed_tokens,
        prefix_cache_hit_limit=0
        if skip_reading_prefix_cache
        else prefix_cache_hit_limit,
        block_hashes=[object()],
    )
    # Same as vllm.v1.request.Request.skip_reading_external_kv.
    request.skip_reading_external_kv = request.prefix_cache_hit_limit is not None

    def get_max_cache_hit_length(bound: int | None = None) -> int:
        # Same as vllm.v1.request.Request.get_max_cache_hit_length.
        limits = (request.num_tokens - 1, request.prefix_cache_hit_limit, bound)
        return min(limit for limit in limits if limit is not None)

    request.get_max_cache_hit_length = get_max_cache_hit_length
    return request


def _make_scheduler(
    requests: list[SimpleNamespace],
    warmth_map: dict[str, int],
    window: int = 64,
    enable_caching: bool = True,
    raise_on_lookup: bool = False,
    cls: type[PrefixAwareScheduler | PrefixAwarePipelineChunkScheduler] = (
        PrefixAwareScheduler
    ),
) -> PrefixAwareScheduler | PrefixAwarePipelineChunkScheduler:
    s = cls.__new__(cls)
    q = FCFSRequestQueue()
    for r in requests:
        q.add_request(r)
    s.waiting = q
    s.kv_holding_waiting = FCFSRequestQueue()
    s.policy = SchedulingPolicy.FCFS
    s.WINDOW = window
    s.current_step = 0
    s._paw_n = 0
    s._paw_cold_tokens = 0
    s._paw_prompt_tokens = 0
    s._paw_scoring_broken = False

    coordinator = MagicMock()

    def find_hit(block_hashes, max_len):
        if raise_on_lookup:
            raise RuntimeError("simulated coordinator failure")
        for r in requests:
            if r.block_hashes is block_hashes:
                # Like the real coordinator, a hit never exceeds max_len.
                return ({}, min(warmth_map.get(r.request_id, 0), max_len), 0)
        return ({}, 0, 0)

    coordinator.find_longest_cache_hit.side_effect = find_hit

    kvm = MagicMock()
    kvm.enable_caching = enable_caching
    kvm.coordinator = coordinator
    s.kv_cache_manager = kvm
    return s


def test_default_knobs():
    assert PrefixAwareScheduler.WINDOW == 64


def test_pipeline_chunk_variant_is_a_chunk_scheduler():
    cls = PrefixAwarePipelineChunkScheduler
    assert issubclass(cls, TpuPipelineChunkScheduler)
    assert is_chunk_scheduler(cls)
    assert is_chunk_scheduler(f"{cls.__module__}.{cls.__qualname__}")
    assert not is_chunk_scheduler(PrefixAwareScheduler)


@pytest.mark.parametrize(
    "cls,base",
    [
        (PrefixAwareScheduler, AsyncScheduler),
        (PrefixAwarePipelineChunkScheduler, TpuPipelineChunkScheduler),
    ],
)
def test_promotes_warmest_within_window(cls, base):
    now = time.time()
    r_cold = _make_request("cold", num_tokens=1000, arrival_time=now - 10)
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r_cold, r_warm], {"cold": 0, "warm": 800}, cls=cls)

    expected = object()

    def schedule(throttle_prefills):
        assert throttle_prefills is True
        assert [r.request_id for r in s.waiting] == ["warm", "cold"]
        return expected

    # The base class's schedule runs after the promotion.
    with patch.object(base, "schedule", side_effect=schedule):
        assert s.schedule(throttle_prefills=True) is expected


@pytest.mark.parametrize(
    "cls,base",
    [
        (PrefixAwareScheduler, AsyncScheduler),
        (PrefixAwarePipelineChunkScheduler, TpuPipelineChunkScheduler),
    ],
)
def test_promotes_in_waiting_while_kv_holding_waiting_holds_a_blocked_request(
    cls, base
):
    """A request blocked on an async KV load stays in kv_holding_waiting and
    vLLM skips it, then admits from waiting in the same step, so waiting is
    promoted too."""
    now = time.time()
    r_cold = _make_request("cold", num_tokens=1000, arrival_time=now - 10)
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r_cold, r_warm], {"cold": 0, "warm": 800}, cls=cls)
    blocked = _make_request("loading", num_tokens=1000, arrival_time=now - 20)
    s.kv_holding_waiting.add_request(blocked)

    def schedule(throttle_prefills):
        assert [r.request_id for r in s.kv_holding_waiting] == ["loading"]
        assert [r.request_id for r in s.waiting] == ["warm", "cold"]

    with patch.object(base, "schedule", side_effect=schedule) as base_schedule:
        s.schedule()
    base_schedule.assert_called_once()


def test_ranks_by_uncached_tokens_not_hit_ratio():
    now = time.time()
    # 100k tokens, 90% cached -> 10k uncached tokens
    r_long = _make_request("long", num_tokens=100_000, arrival_time=now - 10)
    # 20k tokens, 80% cached -> 4k uncached tokens (fewer uncached tokens wins)
    r_short = _make_request("short", num_tokens=20_000, arrival_time=now - 5)
    s = _make_scheduler([r_long, r_short], {"long": 90_000, "short": 16_000})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["short", "long"]


def test_fcfs_order_preserved_when_all_cold():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order == ["r1", "r2"]


def test_preempted_tier_outranks_normal():
    now = time.time()
    r_preempted = _make_request(
        "preempted", num_tokens=1000, arrival_time=now - 5, num_preemptions=1
    )
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 10)
    s = _make_scheduler([r_preempted, r_warm], {"preempted": 0, "warm": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order == ["preempted", "warm"]


def test_window_bounds_evaluation():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 15)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 10)
    r_outside = _make_request("outside", num_tokens=1000, arrival_time=now - 5)
    # window = 2, so r_outside is beyond the inspection window
    s = _make_scheduler(
        [r1, r2, r_outside], {"r1": 100, "r2": 200, "outside": 999}, window=2
    )

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order[0] == "r2"  # r2 was warmest in window [r1, r2]


def test_single_or_empty_queue_is_noop():
    s = _make_scheduler([_make_request("single")], {"single": 500})
    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["single"]


def test_uses_num_computed_tokens_when_present():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, num_computed_tokens=900
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r2", "r1"]


def test_skip_reading_prefix_cache_or_caching_disabled():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, skip_reading_prefix_cache=True
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]

    s_disabled = _make_scheduler(
        [r1, _make_request("r3", num_tokens=1000, arrival_time=now - 5)],
        {"r1": 0, "r3": 900},
        enable_caching=False,
    )
    q_disabled = s_disabled._select_waiting_queue_for_scheduling()
    assert q_disabled is not None
    assert [r.request_id for r in q_disabled] == ["r1", "r3"]


def test_positive_prefix_cache_hit_limit_caps_warmth():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    # 900 tokens are cached, but only the first 100 may be read (as for a
    # prompt-scoring request), so 900 tokens are uncached against r1's 700.
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, prefix_cache_hit_limit=100
    )
    s = _make_scheduler([r1, r2], {"r1": 300, "r2": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]
    s.kv_cache_manager.coordinator.find_longest_cache_hit.assert_any_call(
        r2.block_hashes, 100
    )


def test_coordinator_failure_falls_back_to_fcfs():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 500}, raise_on_lookup=True)

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]
    assert s._paw_scoring_broken is True


class _Probe:
    """An ExternalPrefixProbe connector with a fixed host-resident map."""

    def __init__(self, external: dict[str, int]):
        self.external = external
        self.calls: list[tuple[str, int]] = []

    def peek_external_prefix_tokens(self, request, num_local_tokens):
        self.calls.append((request.request_id, num_local_tokens))
        return self.external.get(request.request_id, 0)


def test_probe_protocol_recognized():
    from vllm_torchtpu.core.external_prefix_probe import ExternalPrefixProbe

    assert isinstance(_Probe({}), ExternalPrefixProbe)
    assert not isinstance(object(), ExternalPrefixProbe)


def test_connector_resident_prefix_counts_as_warm():
    now = time.time()
    r_local = _make_request("local", num_tokens=10_000, arrival_time=now - 10)
    r_host = _make_request("host", num_tokens=10_000, arrival_time=now - 5)
    s = _make_scheduler([r_local, r_host], {"local": 5_000, "host": 1_000})
    probe = _Probe({"host": 8_000})
    s._paw_probe = probe

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    # host: 1k local + 8k loadable = 9k warm beats local's 5k.
    assert [r.request_id for r in q] == ["host", "local"]
    assert ("host", 1_000) in probe.calls


def test_connector_probe_is_cached_and_clamped():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1_000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 100, "r2": 0})
    probe = _Probe({"r2": 50_000})
    s._paw_probe = probe

    # Clamped to the longest cache hit: the prompt minus its last token.
    assert s._prefix_warmth(r2) == 999
    s._prefix_warmth(r2)
    assert len(probe.calls) == 1
    s.current_step += 100  # refresh window passed
    s._prefix_warmth(r2)
    assert len(probe.calls) == 2


def test_connector_probe_ages_with_scheduler_steps_not_ranking_passes():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    s = _make_scheduler([r1], {"r1": 100})
    probe = _Probe({"r1": 300})
    s._paw_probe = probe
    assert s._prefix_warmth(r1) == 400
    # One waiting request: no ranking pass, but the scheduler steps still
    # count, so the cached probe expires after the refresh window.
    for _ in range(7):
        s.current_step += 1
        s._promote_warmest(s.waiting)
        s._prefix_warmth(r1)
    assert len(probe.calls) == 1
    s.current_step += 1
    s._prefix_warmth(r1)
    assert len(probe.calls) == 2


def test_connector_probe_reruns_when_the_local_hit_or_hashes_change():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    warmth = {"r1": 100}
    s = _make_scheduler([r1], warmth)
    probe = _Probe({"r1": 300})
    s._paw_probe = probe

    assert s._prefix_warmth(r1) == 400
    # More of the prompt got cached locally: probed again from the new hit.
    warmth["r1"] = 200
    assert s._prefix_warmth(r1) == 500
    assert probe.calls == [("r1", 100), ("r1", 200)]
    # A new block hash (the prompt grew): probed again.
    r1.block_hashes.append(object())
    s._prefix_warmth(r1)
    assert probe.calls[-1] == ("r1", 200) and len(probe.calls) == 3
    # Unchanged inside the refresh window: cached.
    s._prefix_warmth(r1)
    assert len(probe.calls) == 3


def test_external_warmth_respects_the_cache_hit_limit():
    now = time.time()
    # A prompt-scoring request (positive hit limit) reads no external KV,
    # so the connector's estimate is not counted.
    r1 = _make_request(
        "r1", num_tokens=1_000, arrival_time=now - 10, prefix_cache_hit_limit=100
    )
    s = _make_scheduler([r1], {"r1": 100})
    probe = _Probe({"r1": 900})
    s._paw_probe = probe
    assert s._prefix_warmth(r1) == 100
    assert probe.calls == []


@pytest.mark.parametrize(
    "connector, additional_config, on",
    [
        (_Probe({}), {"paw_connector_warmth": True}, True),
        (_Probe({}), {}, False),
        (_Probe({}), {"paw_connector_warmth": False}, False),
        (object(), {"paw_connector_warmth": True}, False),
        (None, {"paw_connector_warmth": True}, False),
    ],
)
def test_init_probes_the_connector_only_when_the_key_is_set(
    connector, additional_config, on
):
    def base_init(self, *args, **kwargs):
        self.connector = connector
        self.vllm_config = SimpleNamespace(additional_config=additional_config)

    with patch.object(AsyncScheduler, "__init__", base_init):
        s = PrefixAwareScheduler()
    assert (s._paw_probe is connector) if on else (s._paw_probe is None)


def test_init_rejects_a_non_bool_connector_warmth_value():
    def base_init(self, *args, **kwargs):
        self.connector = None
        self.vllm_config = SimpleNamespace(
            additional_config={"paw_connector_warmth": "yes"}
        )

    with (
        patch.object(AsyncScheduler, "__init__", base_init),
        pytest.raises(ValueError, match="paw_connector_warmth"),
    ):
        PrefixAwareScheduler()


def test_connector_probe_failure_disables_probe():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    s = _make_scheduler([r1], {"r1": 100})

    class _Broken:
        def peek_external_prefix_tokens(self, request, num_local_tokens):
            raise RuntimeError("boom")

    s._paw_probe = _Broken()
    assert s._prefix_warmth(r1) == 100
    assert s._paw_probe is None


@pytest.fixture(scope="module")
def real_model_config(tmp_path_factory):
    return _local_model_config(tmp_path_factory)


def _seed_cached_prefix(scheduler, hasher, shared: list[int]) -> None:
    """Run a request over `shared` and finish it, leaving its blocks in the
    prefix cache."""
    seed = _make_real_request("seed", len(shared), hasher, shared_prefix=shared)
    scheduler.add_request(seed)
    scheduler.schedule()
    assert seed.num_computed_tokens == len(shared)
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)


@pytest.mark.parametrize(
    ("scheduler_cls", "expected"),
    [
        # First come, first served: `cold` arrived first and takes the slot;
        # with no cached prefix its first chunk is not clipped.
        (TpuPipelineChunkScheduler, {"cold": 64}),
        # Warmest first: `warm` has 48 of its 64 tokens cached and runs its
        # 16 uncached tokens; `cold` waits.
        (PrefixAwarePipelineChunkScheduler, {"warm": 16}),
    ],
)
def test_real_pipeline_chunk_scheduler_admits_warmest_first(
    real_model_config, scheduler_cls, expected
):
    """The real __init__ chain and TpuPipelineChunkScheduler.schedule after a
    promotion, with chunk limits installed as the engine-core hook does."""
    scheduler, hasher = _build_real_scheduler(
        real_model_config,
        scheduler_cls=scheduler_cls,
        num_blocks=64,
        max_num_seqs=1,
        max_num_batched_tokens=64,
    )
    scheduler.install_chunk_limits(16, None)
    shared = list(range(500, 548))
    _seed_cached_prefix(scheduler, hasher, shared)

    scheduler.add_request(_make_real_request("cold", 64, hasher, seed=1))
    scheduler.add_request(_make_real_request("warm", 64, hasher, shared_prefix=shared))
    out = scheduler.schedule()

    assert out.num_scheduled_tokens == expected
    # The step went through the chunk scheduler's accounting.
    assert scheduler._step_tokens == sum(expected.values())
    assert len(scheduler.waiting) == 1
