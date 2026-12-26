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
"""PrefillSpacingScheduler with VLLM_TPU_PREFILL_SRPT: aged shortest remaining
prefill first over the waiting window, the running prefill chunks and the
reserve, on a real (async) vLLM scheduler over a CPU KV cache.

The scheduler's wall clock is a fake (``pss.time``) and every request's
``arrival_time`` is set explicitly, so aging is deterministic.
"""

import time
from types import SimpleNamespace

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
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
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
from vllm_torchtpu.core import prefill_spacing_scheduler as pss
from vllm_torchtpu.core.prefill_spacing_scheduler import (
    DEFAULT_PAW_SRPT_AGING_FLOOR,
    PrefillSpacingScheduler,
    SyncPrefillSpacingScheduler,
    _srpt_aging_floor_from_config,
)
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    PAW_SRPT_AGING_FLOOR_KEY,
)

BLOCK_SIZE = 16
MODEL = "facebook/opt-125m"
T0 = 1_000_000.0


@pytest.fixture(scope="module")
def model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


@pytest.fixture
def clock(monkeypatch):
    """Fake wall clock for the scheduler (monotonic stays real)."""
    now = SimpleNamespace(t=T0)
    fake = SimpleNamespace(time=lambda: now.t, monotonic=time.monotonic)
    monkeypatch.setattr(pss, "time", fake)
    return now


def _build(
    model_config,
    monkeypatch,
    *,
    srpt: bool,
    aging: float = 10.0,
    spacing_frac: float = 0.0,
    num_blocks: int = 64,
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 64,
    long_prefill_token_threshold: int = 0,
    sync: bool = False,
    additional_config: dict | None = None,
):
    monkeypatch.setenv("VLLM_TPU_PREFILL_SRPT", "1" if srpt else "0")
    monkeypatch.setenv("VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S", str(aging))
    monkeypatch.setenv("VLLM_TPU_PREFILL_SPACING_FRAC", str(spacing_frac))
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            long_prefill_token_threshold=long_prefill_token_threshold,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=not sync,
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
    scheduler_cls = SyncPrefillSpacingScheduler if sync else PrefillSpacingScheduler
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    init_none_hash(sha256)
    return scheduler, get_request_block_hasher(BLOCK_SIZE, sha256)


def _req(rid: str, num_tokens: int, hasher, seed: int, arrival: float) -> Request:
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    r = Request(rid, prompt, params, None, block_hasher=hasher)
    r.arrival_time = arrival
    return r


def test_envs_default_off_and_skip_compile_cache(monkeypatch):
    for k in (
        "VLLM_TPU_PREFILL_SRPT",
        "VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S",
    ):
        monkeypatch.delenv(k, raising=False)
        assert k in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert k not in tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_PREFILL_SRPT is False
    assert envs.VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S == 256.0


def test_env_vars_are_read(model_config, monkeypatch):
    s, _ = _build(model_config, monkeypatch, srpt=True, aging=2048.0)
    assert s.srpt is True
    assert s.srpt_aging == 2048.0


def _replay(model_config, monkeypatch, clock, **kw):
    """A fixed mixed scenario; returns every step's scheduled tokens."""
    s, h = _build(
        model_config,
        monkeypatch,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
        **kw,
    )
    steps = []
    s.add_request(_req("a", 64, h, 1, T0 - 3))
    s.add_request(_req("b", 48, h, 2, T0 - 2))
    for i in range(6):
        if i == 2:
            s.add_request(_req("c", 16, h, 3, clock.t))
            s.add_request(_req("d", 40, h, 4, clock.t))
        steps.append(dict(s.schedule().num_scheduled_tokens))
        clock.t += 0.1
    return steps


def test_aging_zero_matches_off(model_config, monkeypatch, clock):
    """With no aging the SRPT key is the tokens left: same schedule as off."""
    off = _replay(model_config, monkeypatch, clock, srpt=False)
    clock.t = T0
    on = _replay(model_config, monkeypatch, clock, srpt=True, aging=0.0)
    assert on == off


def test_waiting_window_shortest_uncached_first(model_config, monkeypatch, clock):
    """Fresh requests: the shortest uncached prompt is admitted first, even
    behind an older longer one (aging too small to matter)."""
    s, h = _build(
        model_config, monkeypatch, srpt=True, aging=1.0, max_num_batched_tokens=16
    )
    s.add_request(_req("long", 48, h, 1, T0 - 1))
    s.add_request(_req("short", 16, h, 2, T0))
    assert s.schedule().num_scheduled_tokens == {"short": 16}


@pytest.mark.parametrize(("srpt", "first"), [(False, "short"), (True, "long")])
def test_aged_long_prompt_goes_first(model_config, monkeypatch, clock, srpt, first):
    """48 tokens waiting 10 s at 10 tok/s keys at -52, ahead of a fresh 16."""
    s, h = _build(
        model_config, monkeypatch, srpt=srpt, aging=10.0, max_num_batched_tokens=16
    )
    s.add_request(_req("long", 48, h, 1, T0 - 10))
    s.add_request(_req("short", 16, h, 2, T0))
    assert set(s.schedule().num_scheduled_tokens) == {first}


@pytest.mark.parametrize(("srpt", "expected"), [(False, False), (True, True)])
def test_no_starvation_under_stream_of_short_prompts(
    model_config, monkeypatch, clock, srpt, expected
):
    """Four fresh 16-token prompts each step fill the 64-token budget; they
    finish at once. Off, the 48-token prompt never runs; with aging at
    10 tok/s it runs once its key, 48 - 10 * wait, drops below a fresh
    short's 16: after (48 - 16) / 10 = 3.2 s, i.e. step 33 at 0.1 s/step."""
    s, h = _build(
        model_config, monkeypatch, srpt=srpt, aging=10.0, max_num_batched_tokens=64
    )
    s.add_request(_req("long", 48, h, 1, T0))
    ran_at = None
    for step in range(60):
        for j in range(4):
            s.add_request(_req(f"s{step}_{j}", 16, h, 1000 + 4 * step + j, clock.t))
        out = s.schedule().num_scheduled_tokens
        if "long" in out:
            ran_at = step
            break
        assert len(out) == 4
        s.finish_requests(list(out), RequestStatus.FINISHED_ABORTED)
        clock.t += 0.1
    assert (ran_at is not None) == expected
    if expected:
        assert 31 <= ran_at <= 34


def test_running_chunks_ordered_by_aged_key(model_config, monkeypatch, clock):
    """Two running chunks: off, fewest tokens left first; with aging the older
    chunk with more left goes first once its credit covers the difference."""

    def run(srpt):
        s, h = _build(
            model_config,
            monkeypatch,
            srpt=srpt,
            aging=10.0,
            max_num_batched_tokens=24,
            long_prefill_token_threshold=16,
        )
        s.add_request(_req("old", 64, h, 1, T0 - 5))  # 48 left, key -2
        s.add_request(_req("new", 48, h, 2, T0))  # 40 left, key 40
        first = s.schedule().num_scheduled_tokens
        return first, s.schedule().num_scheduled_tokens

    first_off, off = run(False)
    assert first_off == {"new": 16, "old": 8}  # waiting window: shortest first
    assert off == {"new": 16, "old": 8}  # running: new has 32 left vs old 56
    first_on, on = run(True)
    assert first_on == {"old": 16, "new": 8}
    assert on == {"old": 16, "new": 8}


def test_async_ranks_by_tokens_left_after_inflight_chunk(
    model_config, monkeypatch, clock
):
    """Async scheduling advances num_computed_tokens at schedule time, so the
    next step ranks a chunk by what is left after the chunk still in flight
    (no update_from_output between the steps)."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=48,
    )
    assert isinstance(s, AsyncScheduler)
    s.add_request(_req("big", 64, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"big": 48}  # 16 left in flight
    s.add_request(_req("mid", 32, h, 2, T0))
    # big (16 left) goes before mid (32), not by prompt length.
    out = s.schedule().num_scheduled_tokens
    assert list(out) == ["big", "mid"]
    assert out == {"big": 16, "mid": 32}


@pytest.mark.parametrize(("srpt", "big_tokens"), [(False, 64), (True, 8)])
def test_reserve_uses_aged_key(model_config, monkeypatch, clock, srpt, big_tokens):
    """A running chunk leaves budget only to waiting requests that rank ahead
    of it: off, by tokens left (56 > 48: no reserve); with aging the 56-token
    request that waited 10 s (key -44) outranks the fresh chunk (key 48)."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=srpt,
        aging=10.0,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=0,
    )
    s.add_request(_req("big", 112, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"big": 64}  # 48 left
    s.add_request(_req("old", 56, h, 2, T0 - 10))
    out = s.schedule().num_scheduled_tokens
    assert out.get("big", 0) == min(big_tokens, 48)
    if srpt:
        assert out["old"] == 56


def _decoding(model_config, monkeypatch, clock, **kw):
    """A scheduler with one decoding request and two waiting prompts."""
    s, h = _build(model_config, monkeypatch, max_num_batched_tokens=64, **kw)
    s.add_request(_req("dec", 16, h, 1, T0))
    s.schedule()
    s.add_request(_req("long", 48, h, 2, T0 - 10))
    s.add_request(_req("short", 16, h, 3, T0))
    return s


@pytest.mark.parametrize("srpt", [False, True])
def test_spacing_debt_still_defers_all_prefill(model_config, monkeypatch, clock, srpt):
    """SRPT picks which prefill runs, never whether: with decode-only debt
    owed, neither the aged long prompt nor the short one is admitted."""
    s = _decoding(model_config, monkeypatch, clock, srpt=srpt, spacing_frac=0.7)
    s._debt_s = 1.0
    out = s.schedule().num_scheduled_tokens
    assert set(out) == {"dec"}
    s._debt_s = 0.0
    out = s.schedule().num_scheduled_tokens
    assert "dec" in out and {"long", "short"} <= set(out)


@pytest.mark.parametrize("srpt", [False, True])
def test_tpot_hold_still_defers_all_prefill(model_config, monkeypatch, clock, srpt):
    s = _decoding(model_config, monkeypatch, clock, srpt=srpt)
    s.tpot_target_s = 0.02
    monkeypatch.setattr(s, "_hold_for_tpot", lambda decoders, queue: True)
    assert set(s.schedule().num_scheduled_tokens) == {"dec"}


@pytest.mark.parametrize(
    ("srpt", "expected"), [(False, {"dec", "short"}), (True, {"dec"})]
)
def test_priced_hold_runs_fits_in_srpt_order(
    model_config, monkeypatch, clock, srpt, expected
):
    """Priced TPOT hold runs whole prefills that fit the bin, in scheduler
    order. With SRPT the aged long prompt (48 > 32-token bin) is first and the
    base waiting loop stops at it, so the short one waits too: aging keeps a
    starved prompt ahead of fits until a full prefill step runs."""
    s = _decoding(model_config, monkeypatch, clock, srpt=srpt)
    s.tpot_target_s = 0.02
    s.priced = True
    monkeypatch.setattr(s, "_hold_for_tpot", lambda decoders, queue: True)
    monkeypatch.setattr(s, "_fit_tokens", lambda: 32)
    assert set(s.schedule().num_scheduled_tokens) == expected


def test_sync_prefill_spacing_scheduler_runs_srpt_without_async_scheduler(
    model_config, monkeypatch, clock
):
    """SyncPrefillSpacingScheduler uses sync Scheduler (never AsyncScheduler)
    and lets a short waiting prompt cut ahead of a running long prefill."""
    s, h = _build(model_config, monkeypatch, srpt=True, sync=True)
    assert isinstance(s, Scheduler)
    assert not isinstance(s, AsyncScheduler)

    s.add_request(_req("big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"big": 64}

    s.add_request(_req("short", 32, h, 2, T0))
    second = s.schedule().num_scheduled_tokens
    assert second == {"big": 32, "short": 32}


def test_srpt_promotes_and_reserves_waiting_while_kv_holding_blocked(
    model_config, monkeypatch, clock
):
    """An unfinished WAITING_FOR_REMOTE_KVS request in kv_holding_waiting must
    not blind SRPT sorting or budget reservation for ready requests in waiting."""
    s, h = _build(model_config, monkeypatch, srpt=True, aging=0.0, sync=True)
    s.add_request(_req("big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"big": 64}

    # Simulate an in-flight async KV load parked in kv_holding_waiting.
    inflight = _req("loading", 128, h, 2, T0)
    inflight.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    inflight.num_computed_tokens = 112
    s.requests[inflight.request_id] = inflight
    s.kv_holding_waiting.add_request(inflight)
    s.deferred_waiting.add(inflight)

    # Put a long cold prompt ahead of a short prompt in self.waiting.
    s.add_request(_req("cold_long", 208, h, 3, T0))
    s.add_request(_req("short", 32, h, 4, T0))

    second = s.schedule().num_scheduled_tokens
    assert second == {"big": 32, "short": 32}
    assert inflight.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_srpt_reserves_budget_for_completed_remote_kv_waiting(
    model_config, monkeypatch, clock
):
    """A WAITING_FOR_REMOTE_KVS request whose id is already in
    finished_recving_kv_req_ids is ready to admit on this step and must reserve
    budget from a longer running prefill chunk."""
    s, h = _build(model_config, monkeypatch, srpt=True, aging=0.0, sync=True)
    s.add_request(_req("big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"big": 64}

    loaded = _req("loaded", 144, h, 2, T0)
    s.requests[loaded.request_id] = loaded
    assert (
        s.kv_cache_manager.allocate_slots(
            loaded, 0, num_external_computed_tokens=128, delay_cache_blocks=True
        )
        is not None
    )
    loaded.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    loaded.num_computed_tokens = 128  # 16 tokens remaining
    s.kv_holding_waiting.add_request(loaded)
    s.deferred_waiting.add(loaded)
    s.finished_recving_kv_req_ids.add(loaded.request_id)

    def _finish_recv(req: Request) -> None:
        s.finished_recving_kv_req_ids.discard(req.request_id)

    monkeypatch.setattr(s, "_update_waiting_for_remote_kv", _finish_recv)

    second = s.schedule().num_scheduled_tokens
    assert second == {"big": 48, "loaded": 16}


def test_paused_new_excludes_waiting_from_srpt_reserve_and_pending(
    model_config, monkeypatch, clock
):
    """Under PAUSED_NEW, upstream only drains kv_holding_waiting; self.waiting
    must neither cut running prefill chunks nor count as pending."""
    s, h = _build(model_config, monkeypatch, srpt=True, aging=0.0, sync=True)
    s.add_request(_req("big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"big": 64}

    inflight = _req("loading", 128, h, 2, T0 - 50)
    inflight.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    inflight.num_computed_tokens = 112
    s.requests[inflight.request_id] = inflight
    s.kv_holding_waiting.add_request(inflight)
    s.deferred_waiting.add(inflight)

    s.add_request(_req("short", 32, h, 3, T0 - 10))
    s.set_pause_state(PauseState.PAUSED_NEW)

    assert s._oldest_pending_arrival(s.kv_holding_waiting, include_chunks=False) is None
    assert s.schedule().num_scheduled_tokens == {"big": 64}


def test_prefill_spacing_prunes_external_cache_keeping_both_queues(
    model_config, monkeypatch, clock
):
    """PrefillSpacingScheduler prunes stale external-warmth entries while
    retaining live requests from both kv_holding_waiting and waiting."""
    s, h = _build(model_config, monkeypatch, srpt=True, aging=0.0, sync=True)
    s.WINDOW = 2

    hold = _req("hold", 64, h, 1, T0)
    hold.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    hold.num_computed_tokens = 48
    s.requests[hold.request_id] = hold
    s.kv_holding_waiting.add_request(hold)
    s.deferred_waiting.add(hold)

    s.add_request(_req("wait_a", 64, h, 2, T0))
    s.add_request(_req("wait_b", 64, h, 3, T0))
    s._paw_external_cache = {
        "hold": (0, 1, 32, 1),
        "wait_a": (0, 1, 16, 1),
        "wait_b": (0, 1, 16, 1),
        **{f"stale_{i}": (0, 1, 0, 0) for i in range(8)},
    }

    s._promote_all_waiting()
    assert set(s._paw_external_cache) == {"hold", "wait_a", "wait_b"}


def test_oldest_pending_arrival_scans_both_queues_and_completed_kv_loads(
    model_config, monkeypatch, clock
):
    """_oldest_pending_arrival ignores unfinished async loads in
    kv_holding_waiting, still sees self.waiting, and counts finished async loads."""
    s, h = _build(model_config, monkeypatch, srpt=True, aging=0.0, sync=True)

    holding = _req("holding", 128, h, 1, T0 - 100)
    holding.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    holding.num_computed_tokens = 112
    s.requests[holding.request_id] = holding
    s.kv_holding_waiting.add_request(holding)

    waiting_req = _req("waiting_req", 64, h, 2, T0 - 20)
    s.add_request(waiting_req)

    # holding is unfinished -> oldest pending comes from self.waiting.
    assert s._oldest_pending_arrival(s.kv_holding_waiting) == T0 - 20

    # Once holding's KV load completes, it becomes the oldest pending request.
    s.finished_recving_kv_req_ids.add(holding.request_id)
    assert s._oldest_pending_arrival(s.kv_holding_waiting) == T0 - 100


def test_sync_prefill_spacing_scheduler_times_steps_and_bins(model_config, monkeypatch):
    """SyncPrefillSpacingScheduler records step durations between schedule()
    and update_from_output() so spacing and priced-hold bins work in sync mode."""
    mono = {"t": 100.0}
    monkeypatch.setattr(
        pss, "time", SimpleNamespace(time=lambda: T0, monotonic=lambda: mono["t"])
    )
    monkeypatch.setenv("VLLM_TPU_PREFILL_SPACING_MIN_TOKENS", "32")
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_PRICED", "1")
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        spacing_frac=0.5,
        max_num_batched_tokens=64,
        sync=True,
    )
    monkeypatch.setattr(
        pss.SyncPrefixAwareScheduler,
        "update_from_output",
        lambda self, so, mro: {},
    )

    # Step 1: short prefill (16 tokens) -> populates _step_s["prefill"] and _bin_s[512].
    s.add_request(_req("short", 16, h, 1, T0))
    out1 = s.schedule()
    mono["t"] += 0.025
    s.update_from_output(out1, None)  # type: ignore[arg-type]
    assert s._step_s["prefill"] == pytest.approx(0.025)
    assert s._bin_s[512] == pytest.approx(0.025)

    # Step 2: long prompt (64 tokens) -> populates _step_s["long"].
    s.add_request(_req("long", 64, h, 2, T0))
    out2 = s.schedule()
    mono["t"] += 0.120
    s.update_from_output(out2, None)  # type: ignore[arg-type]
    assert s._step_s["long"] == pytest.approx(0.120)


def test_paw_window_additional_config_promotes_past_default_window_and_preserves_hash(
    model_config, monkeypatch, clock
):
    """additional_config['paw_window'] overrides WINDOW on SyncPrefillSpacingScheduler
    so short prompts queued past index 64 are promoted, without changing
    VllmConfig.compute_hash()."""
    s_default, h_default = _build(
        model_config, monkeypatch, srpt=True, aging=0.0, sync=True
    )
    s_wide, h_wide = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        sync=True,
        additional_config={"paw_window": 128},
    )
    assert s_default.WINDOW == 64
    assert s_wide.WINDOW == 128
    assert s_wide.vllm_config.compute_hash() == s_default.vllm_config.compute_hash()

    # Queue 70 long cold prompts, then 1 short prompt past the default 64 window.
    for i in range(70):
        s_default.add_request(_req(f"long_{i}", 256, h_default, i + 1, T0))
        s_wide.add_request(_req(f"long_{i}", 256, h_wide, i + 1, T0))
    s_default.add_request(_req("short_tail", 32, h_default, 999, T0))
    s_wide.add_request(_req("short_tail", 32, h_wide, 999, T0))

    assert "short_tail" not in s_default.schedule().num_scheduled_tokens
    scheduled_wide = s_wide.schedule().num_scheduled_tokens
    assert scheduled_wide["short_tail"] == 32


def test_srpt_aging_floor_config_validation_and_hash_invariance(
    model_config, monkeypatch
):
    assert PAW_SRPT_AGING_FLOOR_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert _srpt_aging_floor_from_config(None) == DEFAULT_PAW_SRPT_AGING_FLOOR
    assert (
        _srpt_aging_floor_from_config(
            SimpleNamespace(additional_config={PAW_SRPT_AGING_FLOOR_KEY: "4096"})
        )
        == 4096
    )
    for bad in (True, False, -1, 1.5, 48.0, None, "abc", []):
        with pytest.raises(ValueError, match="paw_srpt_aging_floor"):
            _srpt_aging_floor_from_config(
                SimpleNamespace(additional_config={PAW_SRPT_AGING_FLOOR_KEY: bad})
            )

    s_base, _ = _build(model_config, monkeypatch, srpt=True, aging=10.0, sync=True)
    s_tuned, _ = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=10.0,
        sync=True,
        additional_config={
            "paw_window": 512,
            "paw_external_weight": 0.8,
            "paw_max_inflight_loads": 4,
            "paw_srpt_aging_floor": 8192,
        },
    )
    assert s_tuned.vllm_config.compute_hash() == s_base.vllm_config.compute_hash()


def test_srpt_aging_floor_protects_hot_turns_and_preserves_cold_fairness(
    model_config, monkeypatch, clock
):
    """With paw_srpt_aging_floor=48, an aged 256-token cold prompt never
    preempts a fresh 32-token hot turn (including reserve from a running chunk),
    cold prompts still drain oldest-first at the floor, a running cold prompt's
    final <=48 chunk drops below the floor to finish, and paw_max_wait_s still
    promotes starving cold prompts via _TIER_AGED."""
    # Unfloored control: aged cold (256 - 1000 = -744) preempts fresh hot (32).
    s_unfloored, h_u = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=10.0,
        max_num_batched_tokens=32,
        sync=True,
    )
    s_unfloored.add_request(_req("cold", 256, h_u, 1, T0 - 100))
    s_unfloored.add_request(_req("hot", 32, h_u, 2, T0))
    assert s_unfloored.schedule().num_scheduled_tokens == {"cold": 32}

    # Floored at 48: fresh hot (48, exact boundary) beats aged cold (floored
    # just above 48), and fresh hot (32) also beats aged cold.
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=10.0,
        max_num_batched_tokens=48,
        sync=True,
        additional_config={"paw_srpt_aging_floor": 48},
    )
    s.add_request(_req("cold_old", 256, h, 1, T0 - 100))
    s.add_request(_req("cold_mid", 128, h, 2, T0 - 50))
    s.add_request(_req("cold_fresh", 96, h, 3, T0))
    s.add_request(_req("hot_eq", 48, h, 4, T0))
    assert s.schedule().num_scheduled_tokens == {"hot_eq": 48}
    s.finish_requests(["hot_eq"], RequestStatus.FINISHED_ABORTED)

    s.max_num_scheduled_tokens = 32
    s.add_request(_req("hot", 32, h, 7, T0))
    assert s.schedule().num_scheduled_tokens == {"hot": 32}
    s.finish_requests(["hot"], RequestStatus.FINISHED_ABORTED)

    # Next step (no hot turn): cold_old beats cold_mid by arrival_time at floor 48,
    # and both beat cold_fresh (key 96).
    assert s.schedule().num_scheduled_tokens == {"cold_old": 32}

    # While cold_old is running (remaining=224 > 48), a new hot turn reserves 16
    # tokens and cuts in immediately on the next step (budget=32 -> 16 cold + 16 hot).
    s.add_request(_req("hot2", 16, h, 5, T0))
    out = s.schedule().num_scheduled_tokens
    assert out == {"cold_old": 16, "hot2": 16}
    s.finish_requests(["hot2"], RequestStatus.FINISHED_ABORTED)

    # Once cold_old's remaining drops to <= 48, its key drops below the floor
    # so it finishes without being preempted by a fresh hot turn.
    cold_old = s.requests["cold_old"]
    cold_old.num_computed_tokens = cold_old.num_tokens - 32
    s.add_request(_req("hot3", 16, h, 6, T0))
    assert s.schedule().num_scheduled_tokens == {"cold_old": 32}

    # paw_max_wait_s upper starvation valve (_TIER_AGED) still overrides floor.
    s_aged, h_a = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=10.0,
        max_num_batched_tokens=32,
        sync=True,
        additional_config={"paw_srpt_aging_floor": 48, "paw_max_wait_s": 60.0},
    )
    monkeypatch.setattr(
        "vllm_torchtpu.core.prefix_aware_scheduler.time",
        SimpleNamespace(time=lambda: clock.t),
    )
    s_aged.add_request(_req("starving_cold", 256, h_a, 1, T0 - 100))
    s_aged.add_request(_req("hot", 32, h_a, 2, T0))
    assert s_aged.schedule().num_scheduled_tokens == {"starving_cold": 32}


def test_external_weight_keeps_window_cold_exact_and_inflight_cap_skips_reserve(
    model_config, monkeypatch, clock
):
    """External weighting ranks HBM ahead of host without inflating _window_cold,
    and external loads capped by paw_max_inflight_loads do not reserve budget
    from running prefill chunks."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        sync=True,
        additional_config={"paw_external_weight": 0.5, "paw_max_inflight_loads": 1},
    )
    s._paw_probe = SimpleNamespace(
        peek_external_prefix_tokens=lambda req, local: 160
        if req.request_id == "ext_wait"
        else 0
    )
    s.add_request(_req("running_big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"running_big": 64}

    # 1 gated external load already in-flight -> cap (1) is reached.
    inflight = _req("inflight", 128, h, 2, T0 - 10)
    inflight.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    inflight.num_computed_tokens = 112
    s.requests[inflight.request_id] = inflight
    s.kv_holding_waiting.add_request(inflight)
    s.deferred_waiting.add(inflight)
    s._paw_gated_load_ids.add(inflight.request_id)

    # ext_wait has 160 external tokens + 16 uncached (176 total); capped -> no reserve!
    s.add_request(_req("ext_wait", 176, h, 3, T0))
    assert s.schedule().num_scheduled_tokens == {"running_big": 64}
    assert s._window_cold == []

    # Lift the cap: ext_wait is now admissible, _window_cold is true 16 (not 96),
    # and its weighted key (176 - 0.5*160 = 96) is < running_big remaining (128).
    s._paw_max_inflight_loads = 2
    s._sorted_at_step = -1
    s._promote_all_waiting()
    assert s._window_cold == [16]
    assert s._window_key == [96.0]


@pytest.mark.parametrize("srpt", [False, True])
def test_preempted_request_preserves_default_reserve_under_normal_and_tight_hbm(
    model_config, monkeypatch, clock, srpt
):
    """Under default knobs, a long preempted waiting request must NOT reserve
    its full uncached tokens ahead of a shorter running prefill chunk (nor
    stall the chunk when tight HBM prevents admitting the preempted request)."""
    # Normal HBM: chunk (36 remaining) finishes alongside 28 tokens of pre (200).
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=srpt,
        aging=0.0,
        max_num_batched_tokens=64,
        num_blocks=64,
        sync=True,
    )
    chunk = _req("chunk", 100, h, 1, T0 - 10)
    s.add_request(chunk)
    assert s.schedule().num_scheduled_tokens == {"chunk": 64}
    pre = _req("pre", 200, h, 2, T0 - 5)
    pre.num_preemptions = 1
    pre.status = RequestStatus.PREEMPTED
    s.requests[pre.request_id] = pre
    s.waiting.add_request(pre)
    assert s.schedule().num_scheduled_tokens == {"chunk": 36, "pre": 28}

    # Tight HBM (10 blocks): pre cannot allocate, chunk must still run step 1.
    s_tight, h_t = _build(
        model_config,
        monkeypatch,
        srpt=srpt,
        aging=0.0,
        max_num_batched_tokens=64,
        num_blocks=10,
        sync=True,
    )
    chunk_t = _req("chunk", 100, h_t, 1, T0 - 10)
    s_tight.add_request(chunk_t)
    assert s_tight.schedule().num_scheduled_tokens == {"chunk": 64}
    pre_t = _req("pre", 200, h_t, 2, T0 - 5)
    pre_t.num_preemptions = 1
    pre_t.status = RequestStatus.PREEMPTED
    s_tight.requests[pre_t.request_id] = pre_t
    s_tight.waiting.add_request(pre_t)
    assert s_tight.schedule().num_scheduled_tokens == {"chunk": 36}


@pytest.mark.parametrize("cap", [0, 2])
def test_max_inflight_loads_caps_real_async_loads_end_to_end(
    model_config, monkeypatch, clock, cap
):
    """End-to-end through upstream Scheduler.schedule() with a fake connector:
    with cap=2, at most 2 external loads enter WAITING_FOR_REMOTE_KVS while
    cold/HBM requests still prefill and capped requests never reach
    allocate_slots; with cap=0 (control), all 5 start at once."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
    )

    from vllm_torchtpu.core.external_prefix_probe import ExternalPrefixProbe

    class _FakeOffloadConnector(KVConnectorBase_V1, ExternalPrefixProbe):
        def __init__(self, ext_tokens_by_req: dict[str, int]) -> None:
            self._ext = ext_tokens_by_req
            self.alloc_reqs: list[str] = []

        def start_load_kv(self, forward_context, **kwargs) -> None:
            return None

        def wait_for_layer_load(self, layer_name: str) -> None:
            return None

        def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
            return None

        def wait_for_save(self) -> None:
            return None

        def peek_external_prefix_tokens(
            self, request: Request, num_local_tokens: int
        ) -> int:
            return max(self._ext.get(request.request_id, 0) - num_local_tokens, 0)

        def get_num_new_matched_tokens(
            self, request: Request, num_computed_tokens: int
        ) -> tuple[int, bool]:
            n = self.peek_external_prefix_tokens(request, num_computed_tokens)
            return (n, n > 0)

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            if num_external_tokens > 0:
                self.alloc_reqs.append(request.request_id)

        def get_loaded_kv_cache_group_ids(self, request):
            return (0,)

        def build_connector_meta(self, scheduler_output):
            return None

    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=128,
        sync=True,
        additional_config={"paw_max_inflight_loads": cap},
    )
    ext_map = {f"ext_{i}": 48 for i in range(5)}
    conn = _FakeOffloadConnector(ext_map)
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    for i in range(5):
        s.add_request(_req(f"ext_{i}", 64, h, i + 1, T0 - (10 - i)))
    s.add_request(_req("cold", 32, h, 99, T0))

    out1 = s.schedule()
    inflight_1 = [
        r.request_id
        for r in s.kv_holding_waiting
        if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    ]
    assert out1.num_scheduled_tokens == {"cold": 32}

    if cap == 0:
        assert len(inflight_1) == 5
        assert len(conn.alloc_reqs) == 5
        return

    assert len(inflight_1) == 2
    assert len(conn.alloc_reqs) == 2

    # Step 2 while 2 loads remain in-flight: 0 new loads start.
    s.finish_requests(["cold"], RequestStatus.FINISHED_ABORTED)
    s.schedule()
    inflight_2 = [
        r.request_id
        for r in s.kv_holding_waiting
        if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    ]
    assert inflight_2 == inflight_1
    assert len(conn.alloc_reqs) == 2

    # Complete one load -> it drains into running AND exactly 1 new load starts.
    finished_id = inflight_1[0]
    s.finished_recving_kv_req_ids.add(finished_id)
    out3 = s.schedule()
    assert finished_id in out3.num_scheduled_tokens
    inflight_3 = [
        r.request_id
        for r in s.kv_holding_waiting
        if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    ]
    assert len(inflight_3) == 2
    assert len(conn.alloc_reqs) == 3


def _make_ext_connector(
    ext_by_req: dict[str, int],
    *,
    is_async: bool = True,
    live_ext_by_req: dict[str, int] | None = None,
):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
    )

    from vllm_torchtpu.core.external_prefix_probe import AsyncExternalPrefixProbe

    class _ExtOffloadConnector(KVConnectorBase_V1, AsyncExternalPrefixProbe):
        external_loads_are_async: bool = is_async

        def __init__(self) -> None:
            self._ext = ext_by_req
            self._live_ext = live_ext_by_req
            self.alloc_reqs: list[str] = []
            self.matched_reqs: list[str] = []
            self.peek_calls: int = 0

        def start_load_kv(self, forward_context, **kwargs) -> None:
            return None

        def wait_for_layer_load(self, layer_name: str) -> None:
            return None

        def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
            return None

        def wait_for_save(self) -> None:
            return None

        def peek_external_prefix_tokens(
            self, request: Request, num_local_tokens: int
        ) -> int:
            self.peek_calls += 1
            return max(self._ext.get(request.request_id, 0) - num_local_tokens, 0)

        def get_num_new_matched_tokens(
            self, request: Request, num_computed_tokens: int
        ) -> tuple[int, bool]:
            self.matched_reqs.append(request.request_id)
            src = self._live_ext if self._live_ext is not None else self._ext
            n = max(src.get(request.request_id, 0) - num_computed_tokens, 0)
            return (n, is_async and n > 0)

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            if num_external_tokens > 0:
                self.alloc_reqs.append(request.request_id)

        def get_loaded_kv_cache_group_ids(self, request):
            return (0,)

        def build_connector_meta(self, scheduler_output):
            return None

    return _ExtOffloadConnector()


def test_async_external_load_skips_compute_reserve(model_config, monkeypatch, clock):
    """When the external prefix probe declares async loads, a waiting request
    about to enter WAITING_FOR_REMOTE_KVS consumes 0 compute tokens on this
    step and must NOT cut a running prefill chunk to reserve compute budget."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=128,
        sync=True,
        additional_config={"paw_external_weight": 0.9, "paw_max_inflight_loads": 4},
    )
    conn = _make_ext_connector({"ext_wait_1": 160, "ext_wait_2": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    s.add_request(_req("running_big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"running_big": 64}

    # Two waiting requests each have 160 external tokens + 16 cold (176 total);
    # async loads enter WAITING_FOR_REMOTE_KVS with 0 compute tokens and share
    # a single 1-token trigger so running_big keeps 63/64 tokens (not 32/64)
    # while BOTH async loads launch immediately in the same step!
    s.add_request(_req("ext_wait_1", 176, h, 2, T0))
    s.add_request(_req("ext_wait_2", 176, h, 3, T0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert s._window_cold == [0, 0]
    assert s._window_is_async == [True, True]
    assert conn.alloc_reqs == ["ext_wait_1", "ext_wait_2"]

    # A compute-ready waiting request (0 external hit) still reserves full budget.
    s.add_request(_req("ready_short", 16, h, 4, T0))
    out2 = s.schedule()
    assert out2.num_scheduled_tokens == {"running_big": 48, "ready_short": 16}


def test_async_external_load_reserve_across_priority_tiers(
    model_config, monkeypatch, clock
):
    """When a PREEMPTED async-load request with a large reserve key sorts ahead
    of a NORMAL async-load request with a smaller reserve key, a running chunk
    whose key sits between them must still reserve 1 token so the waiting loop
    launches both async loads (no priority inversion across tiers)."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=True,
        additional_config={"paw_external_weight": 1.0, "paw_max_inflight_loads": 4},
    )

    # Running chunk R has 256 tokens -> after step 1 (64), remaining key = 192.
    # PREEMPTED P has 512 total / 64 ext -> reserve key = 448 (> 192), sorts 1st.
    # NORMAL B has 176 total / 160 ext -> reserve key = 16 (< 192), sorts 2nd.
    conn = _make_ext_connector({"preempted_big": 64, "normal_short": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    s.add_request(_req("running_mid", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"running_mid": 64}

    req_p = _req("preempted_big", 512, h, 2, T0)
    req_p.num_preemptions = 1
    req_p.status = RequestStatus.PREEMPTED
    req_b = _req("normal_short", 176, h, 3, T0)
    s.add_request(req_b)
    s.add_request(req_p)
    # Restore PREEMPTED status after add_request sets WAITING.
    req_p.status = RequestStatus.PREEMPTED

    out = s.schedule()
    assert s._window_is_async == [True, True]
    assert s._window_key[0] > 192.0 and s._window_key[1] < 192.0
    # R reserves 1 token for async entry trigger -> runs 63/64 tokens and BOTH
    # async loads launch in this step.
    assert out.num_scheduled_tokens == {"running_mid": 63}
    assert conn.alloc_reqs == ["preempted_big", "normal_short"]


def test_sort_queue_window_skips_external_load_check_when_disabled(
    model_config, monkeypatch, clock
):
    """_sort_queue_window must not invoke _would_start_external_load when
    paw_max_inflight_loads == 0 and external_loads_are_async is False."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=128,
        sync=True,
        additional_config={"paw_max_inflight_loads": 0},
    )
    calls = 0

    def _spy(request: Request) -> bool:
        nonlocal calls
        calls += 1
        return False

    monkeypatch.setattr(s, "_would_start_external_load", _spy)
    s.add_request(_req("r1", 64, h, 1, T0))
    s.add_request(_req("r2", 32, h, 2, T0))
    s.schedule()
    assert calls == 0


@pytest.mark.parametrize("sync", [False, True])
def test_async_prefill_only_placeholders_do_not_trigger_spacing_bubbles(
    model_config, monkeypatch, sync
):
    """Finishing max_tokens=1 requests held in running with output placeholders
    under async scheduling must not be counted as active decoders or emit
    spurious 0-token spacing steps (sync=True acts as the sync control)."""
    from vllm.v1.outputs import ModelRunnerOutput

    monkeypatch.setenv("VLLM_TPU_PREFILL_SPACING_MIN_TOKENS", "64")
    mono = [100.0]
    fake_time = SimpleNamespace(time=lambda: T0, monotonic=lambda: mono[0])
    monkeypatch.setattr(pss, "time", fake_time)
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=False,
        spacing_frac=0.5,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=sync,
    )

    def _prefill_req(rid: str, seed: int) -> Request:
        params = SamplingParams(max_tokens=1, ignore_eos=True)
        params.update_from_generation_config({}, 2)
        prompt = [seed * 100_000 + i for i in range(100)]
        r = Request(rid, prompt, params, None, block_hasher=h)
        r.arrival_time = T0
        return r

    def _fake_output(sched_out, completed: dict[str, bool]):
        req_ids = list(sched_out.num_scheduled_tokens.keys())
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=[[42] if completed[rid] else [] for rid in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None for _ in req_ids],
        )

    # Emulate batch_queue_size=2 in async mode: schedule(T+1) runs before
    # update_from_output(T), leaving T's prompt-finishing max_tokens=1 request
    # in self.running with is_prefill_chunk=False and num_output_placeholders=1.
    pending = None
    empty_steps = 0
    for step in range(60):
        s.add_request(_prefill_req(f"p{step}", step + 1))
        out = s.schedule()
        completed = {
            rid: s.requests[rid].num_computed_tokens
            >= s.requests[rid].num_prompt_tokens
            for rid in out.num_scheduled_tokens
        }
        if out.total_num_scheduled_tokens == 0:
            empty_steps += 1
        mono[0] += 0.1
        if sync:
            s.update_from_output(out, _fake_output(out, completed))
        else:
            if pending is not None:
                prev_out, prev_completed = pending
                s.update_from_output(prev_out, _fake_output(prev_out, prev_completed))
            pending = (out, completed)

    assert empty_steps == 0
    assert s._debt_s == 0.0


def test_async_genuine_decoder_with_placeholder_still_triggers_spacing(
    model_config, monkeypatch
):
    """Must-fail control: a real multi-token decoder with an in-flight async
    placeholder must still be recognized as decoding and accumulate debt."""
    monkeypatch.setenv("VLLM_TPU_PREFILL_SPACING_MIN_TOKENS", "64")
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=False,
        spacing_frac=0.5,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
    )
    # Seed step timing so _account charges non-zero debt on a _LONG step.
    s._step_s[pss._LONG] = 0.1
    # Genuine decoder (max_tokens=8): completes 32-tok prompt in step 1 ->
    # enters step 2 in self.running with is_prefill_chunk=False and
    # num_output_placeholders=1, still far from max_tokens.
    s.add_request(_req("dec0", 32, h, 1, T0))
    s.schedule()
    assert len(s.running) == 1
    assert not s.running[0].is_prefill_chunk
    assert s.running[0].num_output_placeholders == 1

    # Add a long prompt (>= 64 tokens); step 2 runs _LONG while dec0 is active.
    s.add_request(_req("long0", 128, h, 2, T0))
    out2 = s.schedule()
    assert out2.total_num_scheduled_tokens > 0
    assert s._debt_s > 0.0


def test_max_ext_penalty_config_caps_rank_but_not_budget_or_hash(
    model_config, monkeypatch, clock
):
    """paw_max_ext_penalty bounds only the external term of the ranking key: a
    host-resident prompt passes a longer cold one, while _window_cold keeps the
    true uncached tokens and the config hash is unchanged."""
    hashes = set()
    for cap, order, cold, key in (
        (0, ["cold", "ext"], [80, 16], [80.0, 96.0]),
        (16, ["ext", "cold"], [16, 80], [32.0, 80.0]),
    ):
        s, h = _build(
            model_config,
            monkeypatch,
            srpt=True,
            aging=0.0,
            sync=True,
            additional_config={"paw_external_weight": 0.5, "paw_max_ext_penalty": cap},
        )
        s._paw_probe = SimpleNamespace(
            peek_external_prefix_tokens=lambda req, local: 160
            if req.request_id == "ext"
            else 0
        )
        s.add_request(_req("ext", 176, h, 1, T0))
        s.add_request(_req("cold", 80, h, 2, T0))
        s._promote_all_waiting()
        assert [r.request_id for r in s.waiting] == order
        assert s._window_cold == cold
        assert s._window_key == key
        hashes.add(s.vllm_config.compute_hash())
    assert len(hashes) == 1


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("srpt", [True, False])
def test_async_load_trigger_blocks_longer_and_tied_cold_one_token_start(
    model_config, monkeypatch, clock, sync, srpt
):
    """The 1-token budget left by a running chunk for an async external load
    must NOT admit a longer or equal-key cold waiting prompt into RUNNING."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=srpt,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=sync,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_inflight_load_blocks": 100000,
        },
    )
    conn = _make_ext_connector({"ext1": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    s.add_request(_req("running_big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"running_big": 64}

    s.add_request(_req("ext1", 176, h, 2, T0))
    s.add_request(_req("tied_wait", 192, h, 3, T0))
    s.add_request(_req("longer_wait", 600, h, 4, T0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert conn.alloc_reqs == ["ext1"]
    assert [r.request_id for r in s.running] == ["running_big"]
    assert s._blocked_behind_running == 2


def test_async_load_stream_prevents_pigeonhole_lockup_under_aging_floor(
    model_config, monkeypatch, clock
):
    """Sustained async external loads must not accumulate 9+ cold chunks in
    RUNNING even when paw_srpt_aging_floor clamps running and waiting keys to
    the exact same floored value."""
    monkeypatch.setenv("VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS", "8")
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=256.0,
        max_num_batched_tokens=64,
        max_num_seqs=32,
        num_blocks=2048,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_inflight_load_blocks": 100000,
            "paw_srpt_aging_floor": 48,
            "paw_window": 2048,
        },
    )
    ext: dict[str, int] = {}
    conn = _make_ext_connector(ext)
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    s.add_request(_req("L0", 1400, h, 1, T0 - 9.0))
    s.schedule()
    for i in range(1, 15):
        s.add_request(_req(f"L{i}", 1400 + 8 * i, h, 1 + i, T0 - 8.0))
    for k in range(12):
        ext[f"e{k}"] = 160
        s.add_request(_req(f"e{k}", 176, h, 100 + k, T0))
        s.schedule()

    assert sum(r.is_prefill_chunk for r in s.running) == 1
    assert len(conn.alloc_reqs) == 12
    # Fast-path gate must block tied floored cold prompts BEFORE live lookup.
    assert set(conn.matched_reqs) == {"L0", *(f"e{k}" for k in range(12))}

    short_tokens = []
    n = 0
    for _ in range(40):
        while sum(1 for r in s.waiting if r.request_id.startswith("s")) < 8:
            n += 1
            s.add_request(_req(f"s{n}", 16, h, 1000 + n, T0))
        out = s.schedule()
        short_tokens.append(
            sum(v for q, v in out.num_scheduled_tokens.items() if q.startswith("s"))
        )
        for r in list(s.running):
            if r.request_id.startswith("s") and r.num_computed_tokens >= 16:
                s.finish_requests(r.request_id, RequestStatus.FINISHED_ABORTED)
    assert short_tokens[0] > 0
    assert sum(short_tokens) >= 2000


def test_tight_hbm_holds_eight_breaks_starvation_on_step_nine(
    model_config, monkeypatch, clock
):
    """Under tight HBM, a held running chunk gets 0 tokens for 8 consecutive
    steps, advances 64 tokens on step 9 once holds=8 triggers, and frees HBM
    so the shorter hot prompt runs without deadlock."""
    monkeypatch.setenv("VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS", "8")
    s_tight, h_t = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=64,
        sync=False,
    )
    shared = [7_000_000 + i for i in range(384)]

    def _mk(rid: str, toks: list[int]) -> Request:
        p = SamplingParams(max_tokens=8, ignore_eos=True)
        p.update_from_generation_config({}, 2)
        r = Request(rid, toks, p, None, block_hasher=h_t)
        r.arrival_time = T0
        return r

    s_tight.add_request(_mk("warm", shared + [1, 2]))
    for _ in range(8):
        s_tight.schedule()
    s_tight.finish_requests("warm", RequestStatus.FINISHED_ABORTED)
    s_tight.add_request(_req("big", 900, h_t, 1, T0))
    for _ in range(9):
        s_tight.schedule()
    s_tight.add_request(_mk("hot", shared + [9_000_000 + i for i in range(64)]))
    big = s_tight.requests["big"]
    hot = s_tight.requests["hot"]

    big_progress = []
    big_done = False
    for _ in range(64):
        out = s_tight.schedule()
        big_progress.append(out.num_scheduled_tokens.get("big", 0))
        if not big_done and big.num_computed_tokens >= 900:
            big_done = True
            s_tight.finish_requests("big", RequestStatus.FINISHED_ABORTED)
        if hot.num_computed_tokens >= 448:
            break
    assert big_progress[:8] == [0] * 8
    assert big_progress[8] == 64
    assert big_done
    assert hot.num_computed_tokens >= 448


def test_start_guard_backstop_blocks_stale_evicted_and_probe_capped_cold_starts(
    model_config, monkeypatch, clock
):
    """When stale external warmth or probe-cap exhaustion lets an in-window
    request pass _handle_blocked_waiting_request, the _reserve_prefill_lookahead
    backstop still blocks it from starting for 1 token when live lookup finds
    no external load, while aged prompts remain exempt."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_inflight_load_blocks": 100000,
        },
    )
    conn = _make_ext_connector(
        {"ext_ok": 160, "stale_evicted": 560},
        live_ext_by_req={"ext_ok": 160, "stale_evicted": 0},
    )
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("ext_ok", 176, h, 2, T0))
    s.add_request(_req("stale_evicted", 600, h, 3, T0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert "stale_evicted" not in out.num_scheduled_tokens
    assert conn.alloc_reqs == ["ext_ok"]
    assert s._blocked_behind_running >= 1

    from vllm_torchtpu.core import prefix_aware_scheduler as pas

    monkeypatch.setattr(
        pas, "time", SimpleNamespace(time=lambda: clock.t, monotonic=time.monotonic)
    )
    s2, h2 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_probes_per_step": 1,
            "paw_max_inflight_load_blocks": 100000,
            "paw_max_wait_s": 10,
        },
    )
    conn2 = _make_ext_connector({"ext_p": 160})
    s2.connector = conn2  # type: ignore[assignment]
    s2._paw_probe = conn2

    s2.add_request(_req("running_big", 256, h2, 1, T0))
    s2.schedule()
    s2.add_request(_req("ext_p", 176, h2, 2, T0))
    s2.add_request(_req("unprobed_cold", 600, h2, 3, T0))
    out2 = s2.schedule()
    assert out2.num_scheduled_tokens == {"running_big": 63}
    assert "unprobed_cold" not in out2.num_scheduled_tokens
    assert conn2.alloc_reqs == ["ext_p"]
    assert s2._blocked_behind_running >= 1

    aged = _req("aged_cold", 600, h2, 4, T0 - 20.0)
    s2.add_request(aged)
    out3 = s2.schedule()
    assert "aged_cold" in out3.num_scheduled_tokens


def test_start_guard_small_window_skips_tail_probes_and_reprobes(
    model_config, monkeypatch, clock
):
    """Both in-window and out-of-window cold prompts are blocked in O(1)
    without re-ranking, probing the tail, or calling live connector lookup."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=512,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_inflight_load_blocks": 100000,
            "paw_window": 2,
        },
    )
    conn = _make_ext_connector({"ext1": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("ext1", 176, h, 2, T0))
    for i in range(32):
        s.add_request(_req(f"cold_{i}", 600 + i, h, 10 + i, T0))

    rank_calls = 0
    orig_rank = s._rank_and_warmth
    local_calls = 0
    orig_local = s._local_hit

    def _counting_rank(req):
        nonlocal rank_calls
        rank_calls += 1
        return orig_rank(req)

    def _counting_local(req):
        nonlocal local_calls
        local_calls += 1
        return orig_local(req)

    monkeypatch.setattr(s, "_rank_and_warmth", _counting_rank)
    monkeypatch.setattr(s, "_local_hit", _counting_local)
    conn.matched_reqs.clear()
    conn.peek_calls = 0

    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert s._blocked_behind_running == 32
    # Only the 2-request window is ranked/probed; the 31 tail requests incur 0!
    assert rank_calls == 2
    assert local_calls == 2
    assert conn.peek_calls == 2
    assert conn.matched_reqs == ["ext1"]


def test_start_guard_blocks_weighted_sync_external_load_stealing_reserve(
    model_config, monkeypatch, clock
):
    """A synchronous external load (external_loads_are_async=False) whose
    weighted key exceeds a cut running chunk must not bypass the fast-path
    gate or steal reserved budget from a shorter waiting prompt."""
    s_sync, h1 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=True,
        additional_config={"paw_external_weight": 0.5},
    )
    conn_sync = _make_ext_connector({"pre_sync": 240}, is_async=False)
    s_sync.connector = conn_sync  # type: ignore[assignment]
    s_sync._paw_probe = conn_sync
    s_sync.add_request(_req("running", 256, h1, 1, T0))
    assert s_sync.schedule().num_scheduled_tokens == {"running": 64}
    pre_sync = _req("pre_sync", 336, h1, 2, T0)
    pre_sync.num_preemptions = 1
    pre_sync.status = RequestStatus.PREEMPTED
    s_sync.requests[pre_sync.request_id] = pre_sync
    s_sync.waiting.add_request(pre_sync)
    s_sync.add_request(_req("short", 16, h1, 3, T0))
    conn_sync.matched_reqs.clear()
    out_sync = s_sync.schedule()
    assert out_sync.num_scheduled_tokens == {"running": 48, "short": 16}
    assert conn_sync.matched_reqs == ["short"]


def test_start_guard_preserves_lookahead_trim_packing_without_reserve(
    model_config, monkeypatch, clock
):
    """Pure lookahead trim with _reserve={} and long_prefill_token_threshold=32
    must not block a longer waiting prompt from packing remaining budget."""
    s_la, h2 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
        max_num_seqs=16,
        num_blocks=256,
        sync=True,
    )
    s_la.num_prefill_lookahead = 3
    s_la.add_request(_req("r_la", 98, h2, 1, T0))
    assert s_la.schedule().num_scheduled_tokens == {"r_la": 64}  # 34 left
    s_la.add_request(_req("w_long", 600, h2, 2, T0))
    out_la = s_la.schedule()
    assert out_la.num_scheduled_tokens == {"r_la": 31, "w_long": 32}


def test_start_guard_blocks_cold_start_behind_preempted_replay_chunk(
    model_config, monkeypatch, clock
):
    """A PREEMPTED replay chunk (num_computed > num_prompt_tokens but still
    < num_tokens) must still block 1-token cold admission behind its reserve."""
    s_rep, h3 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={"paw_external_weight": 0.9},
    )
    conn_rep = _make_ext_connector({"ext_r": 160})
    s_rep.connector = conn_rep  # type: ignore[assignment]
    s_rep._paw_probe = conn_rep
    replay = _req("replay", 16, h3, 1, T0)
    replay.append_output_token_ids([5] * 256)
    s_rep.add_request(replay)
    assert s_rep.schedule().num_scheduled_tokens == {"replay": 64}
    s_rep.add_request(_req("ext_r", 176, h3, 2, T0))
    s_rep.add_request(_req("cold_r", 600, h3, 3, T0))
    out_rep = s_rep.schedule()
    assert out_rep.num_scheduled_tokens == {"replay": 63}
    assert "cold_r" not in out_rep.num_scheduled_tokens


def test_start_guard_does_not_block_priced_hold_fitting_prompts(
    model_config, monkeypatch, clock
):
    """Under priced TPOT hold (_fit_cap=512), a running chunk cut by reserve
    then zeroed by priced hold must not block whole prompts fitting _fit_cap."""
    s_fit, h4 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=100.0,
        max_num_batched_tokens=1024,
        max_num_seqs=16,
        num_blocks=512,
        sync=False,
    )
    s_fit.add_request(_req("dec", 16, h4, 1, T0))
    assert s_fit.schedule().num_scheduled_tokens == {"dec": 16}
    s_fit.add_request(_req("big", 2047, h4, 2, T0 - 9.0))
    assert s_fit.schedule().num_scheduled_tokens == {"dec": 1, "big": 1023}  # 1024 left
    s_fit.tpot_target_s = 0.02
    s_fit.priced = True
    monkeypatch.setattr(s_fit, "_hold_for_tpot", lambda decoders, queue: True)
    monkeypatch.setattr(s_fit, "_fit_tokens", lambda: 512)
    s_fit.add_request(_req("short_fit", 32, h4, 3, T0))
    s_fit.add_request(_req("mid_fit", 176, h4, 4, T0))
    out_fit = s_fit.schedule()
    assert out_fit.num_scheduled_tokens.get("short_fit") == 32
    assert out_fit.num_scheduled_tokens.get("mid_fit") == 176


def test_start_guard_exempts_rescued_preempted_request(
    model_config, monkeypatch, clock
):
    """A PREEMPTED request chosen as _rescue_id must stay exempt even though
    _rank_and_warmth keeps its finite _TIER_PREEMPTED reserve key."""
    s_res, h5 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_rescue_wait_s": 10,
            "paw_rescue_permille": 1000,
        },
    )
    conn_res = _make_ext_connector({"ext_res": 160})
    s_res.connector = conn_res  # type: ignore[assignment]
    s_res._paw_probe = conn_res
    s_res.add_request(_req("running_r", 256, h5, 1, T0))
    s_res.schedule()
    pre_res = _req("pre_res", 600, h5, 2, T0 - 20.0)
    pre_res.num_preemptions = 1
    pre_res.status = RequestStatus.PREEMPTED
    s_res.requests[pre_res.request_id] = pre_res
    s_res.waiting.add_request(pre_res)
    s_res.add_request(_req("ext_res", 176, h5, 3, T0))
    out_res = s_res.schedule()
    assert s_res._rescue_id == "pre_res"
    assert "pre_res" in out_res.num_scheduled_tokens


def test_start_guard_finalizes_landed_remote_kv_loads_when_blocked(
    model_config, monkeypatch, clock
):
    """A landed WAITING_FOR_REMOTE_KVS request blocked behind an unfinished
    running chunk must still finalize via Scheduler._handle_blocked_waiting_request
    so its loaded HBM blocks become cacheable (and failed loads free blocks)."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={"paw_external_weight": 0.9},
    )
    conn = _make_ext_connector({"landed_big": 64, "ext_trig": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn

    # Launch landed_big as an async external load (64 ext tokens, 536 cold).
    s.add_request(_req("landed_big", 600, h, 1, T0))
    s.schedule()
    req_landed = s.requests["landed_big"]
    assert req_landed.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Start a shorter running chunk (256 -> 192 left < 536 cold of landed_big).
    s.add_request(_req("running_mid", 256, h, 2, T0))
    s.schedule()

    # Mark landed_big finished receiving and trigger a 1-token reserve on running_mid.
    s.finished_recving_kv_req_ids.add("landed_big")
    s.add_request(_req("ext_trig", 176, h, 3, T0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_mid": 63}
    assert "landed_big" not in out.num_scheduled_tokens
    # Finalized even though blocked: promoted to WAITING and removed from finished set.
    assert req_landed.status == RequestStatus.WAITING
    assert "landed_big" not in s.finished_recving_kv_req_ids
    assert req_landed.num_computed_tokens == 64


def test_start_guard_restores_deferred_waiting_and_capacity_bound(
    model_config, monkeypatch, clock
):
    """Rows blocked by the start guard must not remain in deferred_waiting or
    falsely clear prefill_capacity_bound."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={"paw_external_weight": 0.9},
    )
    conn = _make_ext_connector({"ext1": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn
    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("ext1", 176, h, 2, T0))
    cold = _req("cold_wait", 600, h, 3, T0)
    s.add_request(cold)

    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert cold not in s.deferred_waiting
    assert s.prefill_capacity_bound is True


def test_start_guard_caps_unprobed_live_lookups_under_probe_cap(
    model_config, monkeypatch, clock
):
    """With paw_max_probes_per_step > 0, unprobed window rows must reserve 1
    token as async candidates and cap live connector lookups per step."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=512,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_probes_per_step": 2,
            "paw_window": 256,
        },
    )
    conn = _make_ext_connector({"ext0": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn
    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("ext0", 176, h, 2, T0))
    for i in range(25):
        s.add_request(_req(f"cold_{i}", 600 + i, h, 10 + i, T0))

    conn.matched_reqs.clear()
    out = s.schedule()
    # running_big keeps 63/64 (not cut to 0) and live lookups are capped at <= 3.
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert len(conn.matched_reqs) <= 3


def test_start_guard_releases_starved_chunk_when_reserved_budget_is_stranded(
    model_config, monkeypatch, clock
):
    """When a hidden-hit async connector returns peek=0 so _plan_reserve cuts
    the running chunk to 0, _update_starved accelerates release on the next step."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={"paw_external_weight": 0.9},
    )
    # peek returns 0 (hidden hit), live lookup returns async external load!
    conn = _make_ext_connector({}, live_ext_by_req={"hidden_ext": 64})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn
    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("hidden_ext", 80, h, 2, T0))
    s.add_request(_req("cold_wait", 600, h, 3, T0))
    out1 = s.schedule()
    assert out1.num_scheduled_tokens == {}
    # Stranded budget accelerated starved to max_starved_steps -> step 2 runs!
    assert s._starved.get("running_big") == s.max_starved_steps
    out2 = s.schedule()
    assert out2.num_scheduled_tokens == {"running_big": 64}


def test_start_guard_caps_reserve_by_threshold_and_ignores_nonbinding_reserve(
    model_config, monkeypatch, clock
):
    """_plan_reserve caps each waiting prompt's reserve at
    long_prefill_token_threshold, and a non-binding reserve must not block a
    longer waiting prompt from filling leftover threshold-capped budget."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=16,
        max_num_seqs=16,
        num_blocks=256,
        sync=True,
    )
    s.add_request(_req("r_big", 256, h, 1, T0))
    assert s.schedule().num_scheduled_tokens == {"r_big": 64}  # 192 left
    # w_mid (128 < 192) would reserve 128 without threshold cap, cutting r_big
    # to 0; capped at 16, r_big keeps 16 (non-binding) and w_long packs too!
    s.add_request(_req("w_mid", 128, h, 2, T0))
    s.add_request(_req("w_long", 600, h, 3, T0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"r_big": 16, "w_mid": 16, "w_long": 16}


def test_start_guard_blocks_out_of_window_aged_prompt(model_config, monkeypatch, clock):
    """Out-of-window aged rows are not exempt (no reserve was sized for them)."""
    from vllm_torchtpu.core import prefix_aware_scheduler as pas

    monkeypatch.setattr(
        pas, "time", SimpleNamespace(time=lambda: clock.t, monotonic=time.monotonic)
    )
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_window": 2,
            "paw_max_wait_s": 10,
        },
    )
    conn = _make_ext_connector({"ext1": 160})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn
    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("ext1", 176, h, 2, T0))
    s.add_request(_req("in_win_cold", 600, h, 3, T0))
    # 3rd request sits outside paw_window=2 despite being aged.
    s.add_request(_req("out_win_aged", 600, h, 4, T0 - 20.0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 63}
    assert "out_win_aged" not in out.num_scheduled_tokens


def test_start_guard_uses_min_key_across_multiple_cut_chunks(
    model_config, monkeypatch, clock
):
    """Two cut running chunks enforce the minimum cut key (blocking a waiting
    row whose key sits between them)."""
    s2, h2 = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={"paw_external_weight": 0.9},
    )
    conn2 = _make_ext_connector({"ext2": 160})
    s2.connector = conn2  # type: ignore[assignment]
    s2._paw_probe = conn2
    s2.add_request(_req("r_short", 192, h2, 1, T0))
    s2.add_request(_req("r_long", 332, h2, 2, T0))
    s2.schedule()  # admits r_short (64 -> 128 left)
    r_long = s2.requests["r_long"]
    s2.waiting.remove_request(r_long)
    r_long.status = RequestStatus.RUNNING
    r_long.num_computed_tokens = 32
    r_long.is_prefill_chunk = True
    s2.running.append(r_long)  # 300 left
    s2.add_request(_req("ext2", 176, h2, 3, T0))
    s2.add_request(_req("between", 200, h2, 4, T0))
    out2 = s2.schedule()
    assert out2.num_scheduled_tokens == {"r_short": 63}
    assert "between" not in out2.num_scheduled_tokens


def test_start_guard_probed_cold_short_request_keeps_full_reserve_at_probe_cap(
    model_config, monkeypatch, clock
):
    """When paw_max_probes_per_step=1 is exhausted by probing a single cold
    short prompt (without an in-flight load cap), its confirmed-miss result
    stays cached in _paw_step_has_ext so it reserves all 48 tokens, not 1."""
    s, h = _build(
        model_config,
        monkeypatch,
        srpt=True,
        aging=0.0,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        num_blocks=256,
        sync=False,
        additional_config={
            "paw_external_weight": 0.9,
            "paw_max_probes_per_step": 1,
        },
    )
    conn = _make_ext_connector({})
    s.connector = conn  # type: ignore[assignment]
    s._paw_probe = conn
    s.add_request(_req("running_big", 256, h, 1, T0))
    s.schedule()
    s.add_request(_req("short_cold", 48, h, 2, T0))
    out = s.schedule()
    assert out.num_scheduled_tokens == {"running_big": 16, "short_cold": 48}
