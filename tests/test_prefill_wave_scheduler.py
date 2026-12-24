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
"""PrefillWaveScheduler tests on a real AsyncScheduler, through schedule()."""

from types import SimpleNamespace
from typing import Literal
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
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core.experimental import (
    prefill_wave_scheduler as prefill_wave_mod,
)
from vllm_torchtpu.core.experimental.prefill_wave_scheduler import (
    PrefillWaveScheduler,
)

BLOCK_SIZE = 16
MODEL = "facebook/opt-125m"


@pytest.fixture(scope="module")
def shared_model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


def _build_real_scheduler(
    model_config: ModelConfig,
    *,
    num_blocks: int = 32,
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 64,
    long_prefill_token_threshold: int = 0,
    enable_prefix_caching: bool = True,
    mamba_align: bool = False,
    pipeline_parallel_size: int = 1,
    speculative_config: SpeculativeConfig | None = None,
    async_scheduling: bool = True,
    policy: Literal["fcfs", "priority"] = "fcfs",
    prefill_schedule_interval: int = 1,
    kv_transfer_config: KVTransferConfig | None = None,
):
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            long_prefill_token_threshold=long_prefill_token_threshold,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=async_scheduling,
            policy=policy,
            prefill_schedule_interval=prefill_schedule_interval,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=enable_prefix_caching,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
        kv_transfer_config=kv_transfer_config,
    )
    if pipeline_parallel_size != 1:
        # Set after VllmConfig validation so CPU tests do not require TPU devices
        # while PrefillWaveScheduler.__init__ still observes real use_pp=True.
        vllm_config.parallel_config.pipeline_parallel_size = pipeline_parallel_size
    groups = [
        KVCacheGroup.from_layers(
            {
                "layer0": FullAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=BLOCK_SIZE,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.float16,
                    )
                )
            }
        )
    ]
    if mamba_align:
        groups.append(
            KVCacheGroup.from_layers(
                {
                    "mamba0": MambaManager.layer_config(
                        MambaSpec(
                            shapes=((4, 4),),
                            dtypes=(torch.float16,),
                            block_size=BLOCK_SIZE,
                        ),
                        enable_prefix_caching=enable_prefix_caching,
                        num_prefill_checkpoint_blocks=1,
                        prefill_checkpoint_alignment=BLOCK_SIZE,
                    )
                }
            )
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    scheduler = PrefillWaveScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    return scheduler, hasher


def _make_real_request(
    request_id: str,
    num_tokens: int,
    hasher,
    *,
    max_tokens: int = 16,
    seed: int = 0,
    status: RequestStatus = RequestStatus.WAITING,
) -> Request:
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    req = Request(request_id, prompt, params, None, block_hasher=hasher)
    req.status = status
    return req


def _step_and_commit(scheduler: PrefillWaveScheduler, token_id: int = 42):
    """Run schedule() and commit dummy sampled tokens for scheduled requests."""
    out = scheduler.schedule()
    req_ids = list(out.num_scheduled_tokens.keys())
    if req_ids:
        running_by_id = {r.request_id: r for r in scheduler.running}
        sampled_token_ids = [
            [] if running_by_id[rid].is_prefill_chunk else [token_id] for rid in req_ids
        ]
        runner_out = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None for _ in req_ids],
        )
        scheduler.update_from_output(out, runner_out)
    return out


def test_wave_holds_completed_prefills_then_decodes_together(shared_model_config):
    """Completed prefills wait until the KV-bounded wave fills, then decode together."""
    # Each request: 32 prompt + 16 max_tokens -> 48 tokens -> 3 blocks.
    # With 7 usable blocks (num_blocks=8, 1 null block), 2 requests fit (6 blocks),
    # 3rd does not (9 > 7).
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=32,
    )
    for i in range(3):
        scheduler.add_request(
            _make_real_request(f"r{i}", 32, hasher, max_tokens=16, seed=i + 1)
        )

    # Step 1: admit r0 (32 tokens fills token budget).
    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 32}

    # Step 2: r0 is held so step 2 stays pure prefill for r1.
    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r1": 32}

    # Step 3: wave is now full (r2 needs 9 > 7 blocks); lock and decode r0+r1 together.
    out3 = _step_and_commit(scheduler)
    assert set(out3.num_scheduled_tokens) == {"r0", "r1"}
    assert all(n == 1 for n in out3.num_scheduled_tokens.values())
    assert scheduler._decode_wave_locked is True
    assert scheduler._wave_peak_running == 2
    assert [r.request_id for r in scheduler.waiting] == ["r2"]


def test_oversized_request_admitted_alone_when_idle(shared_model_config):
    """A request whose worst-case wave footprint exceeds the pool runs when idle."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=5,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    # 32 prompt + 128 max_tokens -> 10 blocks > 4 free blocks, but prompt fits (2).
    # max_num_batched_tokens=64 allows both big (32) and small (16) under an
    # unrestricted fallback; restricting to {target.request_id} keeps small waiting.
    scheduler.add_request(_make_real_request("big", 32, hasher, max_tokens=128, seed=1))
    scheduler.add_request(_make_real_request("small", 16, hasher, max_tokens=8, seed=2))

    out = _step_and_commit(scheduler)
    assert set(out.num_scheduled_tokens) == {"big"}
    assert [r.request_id for r in scheduler.waiting] == ["small"]


def test_skipped_head_does_not_admit_unapproved_tail(shared_model_config, monkeypatch):
    """Restricting queues to approved_ids prevents admitting an unapproved tail."""
    # Free blocks = 7 (num_blocks=8 minus null block).
    # r0: 32 prompt + 16 max_tokens = 3 blocks (fits).
    # r1: 32 prompt + 80 max_tokens = 7 blocks -> 3 + 7 = 10 > 7 (NOT approved).
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    r0 = _make_real_request("r0", 32, hasher, max_tokens=16, seed=1)
    r1 = _make_real_request("r1", 32, hasher, max_tokens=80, seed=2)
    scheduler.add_request(r0)
    scheduler.add_request(r1)

    # Simulate upstream skipping r0 on this step (e.g., LoRA/connector rejection)
    # while leaving waiting visible to super().schedule().
    orig_super_schedule = PrefillWaveScheduler.__mro__[1].schedule

    def skip_r0_schedule(self, *args, **kwargs):
        # Verify r1 is not visible in waiting during super().schedule().
        assert [r.request_id for r in self.waiting] == ["r0"]
        # Pretend upstream rejected r0 and admitted nothing.
        r0_popped = self.waiting.pop_request()
        out = orig_super_schedule(self, *args, **kwargs)
        self.waiting.prepend_request(r0_popped)
        return out

    monkeypatch.setattr(PrefillWaveScheduler.__mro__[1], "schedule", skip_r0_schedule)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {}
    # Both r0 and r1 remain in waiting in order; r1 was never admitted.
    assert [r.request_id for r in scheduler.waiting] == ["r0", "r1"]
    assert scheduler.running == []


def test_mamba_align_mode_does_not_mutate_checkpoints_during_wave_probe(
    shared_model_config,
):
    """Wave probes pass apply_admission_cap=True so Mamba checkpoints stay clean."""
    # max_num_batched_tokens=128 ensures r1 is actually probed (not skipped by
    # token budget) and rejected by the KV budget (num_blocks=8 -> 7 free blocks:
    # r0 needs 5 blocks, r0+r1 needs 9 > 7). Using a non-block-aligned prompt
    # (24 tokens, max_tokens=8 -> wave tokens=31) ensures MambaManager computes
    # an internal checkpoint at 16 and would write _checkpoints["r1"] if
    # apply_admission_cap were False.
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        enable_prefix_caching=True,
        mamba_align=True,
    )
    r0 = _make_real_request("r0", 32, hasher, max_tokens=32, seed=1)
    r1 = _make_real_request("r1", 24, hasher, max_tokens=8, seed=2)
    scheduler.add_request(r0)
    scheduler.add_request(r1)

    out = _step_and_commit(scheduler)
    assert set(out.num_scheduled_tokens) == {"r0"}
    assert [r.request_id for r in scheduler.waiting] == ["r1"]
    mamba_mgr = scheduler.kv_cache_manager.coordinator.single_type_managers[1]
    assert isinstance(mamba_mgr, MambaManager)
    assert "r1" not in mamba_mgr._checkpoints


def test_waiting_scan_stops_once_token_budget_is_filled(
    shared_model_config, monkeypatch
):
    """_select_admissible_into_wave stops probing once uncached tokens fill the step."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=128,
        max_num_seqs=32,
        max_num_batched_tokens=64,
    )
    for i in range(10):
        scheduler.add_request(
            _make_real_request(f"r{i}", 64, hasher, max_tokens=8, seed=i + 1)
        )

    probes = 0
    orig_hit = scheduler._get_local_prefix_cache_hit

    def counting_hit(req):
        nonlocal probes
        probes += 1
        return orig_hit(req)

    monkeypatch.setattr(scheduler, "_get_local_prefix_cache_hit", counting_hit)
    approved, _, _, _ = scheduler._select_admissible_into_wave()
    assert approved == {"r0"}
    assert probes == 1


def test_grammar_pending_request_is_not_starved(shared_model_config):
    """A WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR request reaches unpaused schedule()."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=16,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    req = _make_real_request(
        "gram",
        32,
        hasher,
        max_tokens=8,
        seed=1,
        status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
    )
    # Mark grammar ready so real AsyncScheduler promotes it during unpaused schedule().
    req.structured_output_request = SimpleNamespace(  # type: ignore[assignment]
        grammar=object()
    )
    scheduler.add_request(req)

    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"gram": 32}
    assert req.status == RequestStatus.RUNNING


def test_upstream_rejection_with_decoding_straggler_locks_wave(shared_model_config):
    """If a straggler decodes while upstream rejects the waiting target, wave locks."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=32,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    # Admit and prefill s0 (straggler) and n0 (new-wave request).
    s0 = _make_real_request("s0", 16, hasher, max_tokens=16, seed=1)
    n0 = _make_real_request("n0", 16, hasher, max_tokens=16, seed=2)
    scheduler.add_request(s0)
    scheduler.add_request(n0)
    _step_and_commit(scheduler)
    assert {r.request_id for r in scheduler.running} == {"s0", "n0"}
    # Mark s0 as an exempt prior-wave straggler and add waiting target w0.
    scheduler._straggler_req_ids = {"s0"}
    scheduler._decode_wave_locked = False
    w0 = _make_real_request(
        "w0",
        16,
        hasher,
        max_tokens=16,
        seed=3,
        status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
    )
    # Grammar is NOT ready (structured_output_request is None), so upstream
    # rejects w0 while s0 decodes 1 token.
    scheduler.add_request(w0)

    out = _step_and_commit(scheduler)
    assert out.num_scheduled_tokens == {"s0": 1}
    assert scheduler._decode_wave_locked is True
    assert scheduler._wave_peak_running == 2

    # Next step: wave is locked, so held n0 is released to decode alongside s0.
    out2 = _step_and_commit(scheduler)
    assert set(out2.num_scheduled_tokens) == {"s0", "n0"}


def test_straggler_unlock_with_zero_admissible_does_not_relock(shared_model_config):
    """Unlocking at 1/4 peak keeps stragglers exempt if KV is still full."""
    # Free blocks = 15 (num_blocks=16 minus null block).
    # 4 running requests of 16 prompt + 32 max_tokens (3 blocks each = 12 blocks).
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=16,
        max_num_seqs=8,
        max_num_batched_tokens=64,
    )
    reqs = [
        _make_real_request(f"r{i}", 16, hasher, max_tokens=32, seed=i + 1)
        for i in range(4)
    ]
    for r in reqs:
        scheduler.add_request(r)
    _step_and_commit(scheduler)
    assert len(scheduler.running) == 4

    # Lock the wave at peak = 4 by adding a waiting request that doesn't fit
    # (12 + 12 = 24 > 15 blocks).
    big_wait = _make_real_request("w0", 16, hasher, max_tokens=176, seed=10)
    scheduler.add_request(big_wait)
    _step_and_commit(scheduler)
    assert scheduler._decode_wave_locked is True
    assert scheduler._wave_peak_running == 4

    # Finish 3 of the 4 requests -> 1 running (1 * 4 <= 4) -> unlocks with r0 straggler.
    # w0 needs 12 blocks + r0 needs 3 blocks = 15; add another block to w0 so
    # admissible == 0 even with only r0 running.
    for rid in ("r1", "r2", "r3"):
        scheduler.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
    scheduler.waiting.remove_requests(list(scheduler.waiting))
    scheduler.add_request(
        _make_real_request("w_huge", 16, hasher, max_tokens=240, seed=11)
    )

    out = _step_and_commit(scheduler)
    assert out.num_scheduled_tokens == {"r0": 1}
    assert scheduler._decode_wave_locked is False
    assert scheduler._straggler_req_ids == {"r0"}
    assert scheduler._wave_peak_running == 4


@pytest.mark.parametrize(
    ("pipeline_parallel_size", "speculative_config", "policy", "use_connector"),
    [
        pytest.param(2, None, "fcfs", False, id="pp_enabled"),
        pytest.param(
            1,
            SpeculativeConfig(
                method="ngram",
                num_speculative_tokens=2,
                prompt_lookup_max=4,
            ),
            "fcfs",
            False,
            id="speculative_enabled",
        ),
        pytest.param(1, None, "priority", False, id="priority_policy"),
        pytest.param(1, None, "fcfs", True, id="connector_enabled"),
    ],
)
def test_falls_back_when_prerequisites_unmet(
    shared_model_config,
    monkeypatch,
    pipeline_parallel_size,
    speculative_config,
    policy,
    use_connector,
):
    """PrefillWaveScheduler disables wave mode when prerequisites are unmet."""
    warnings: list[tuple] = []
    monkeypatch.setattr(
        prefill_wave_mod.logger,
        "warning_once",
        lambda *args, **kwargs: warnings.append(args),
    )
    kv_transfer_config = None
    if use_connector:
        kv_transfer_config = KVTransferConfig(
            kv_connector="DecodeBenchConnector",
            kv_role="kv_both",
        )
        fake_connector = MagicMock(requires_kv_delivery=False)
        fake_connector.get_num_new_matched_tokens.return_value = (0, False)
        fake_connector.get_finished.return_value = (None, None)
        fake_connector.build_connector_meta.return_value = None
        monkeypatch.setattr(
            KVConnectorFactory,
            "create_connector",
            lambda *_args, **_kwargs: fake_connector,
        )
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        pipeline_parallel_size=pipeline_parallel_size,
        speculative_config=speculative_config,
        async_scheduling=False,
        policy=policy,
        kv_transfer_config=kv_transfer_config,
    )
    assert scheduler._prefill_wave_enabled is False
    assert len(warnings) == 1
    assert "PrefillWaveScheduler disabled" in warnings[0][0]

    # 7 free blocks; each request has 16 prompt + 32 max_tokens (3-4 wave blocks).
    # Wave mode would cap step 1 to at most 2 requests; fallback AsyncScheduler
    # admits all 3 prompts (3 ISL blocks <= 7, 48 <= 64 tokens).
    for i in range(3):
        scheduler.add_request(
            _make_real_request(f"r{i}", 16, hasher, max_tokens=32, seed=i + 1)
        )
    out = _step_and_commit(scheduler)
    assert out.num_scheduled_tokens == {"r0": 16, "r1": 16, "r2": 16}
    assert scheduler._decode_wave_locked is False


def test_paused_schedule_does_not_lock_partial_decode_wave(shared_model_config):
    """Calling schedule() while paused does not lock a partially filled wave."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=16,
        max_num_seqs=4,
        max_num_batched_tokens=32,
    )
    scheduler.add_request(_make_real_request("r0", 32, hasher, max_tokens=16, seed=1))
    scheduler.add_request(_make_real_request("r1", 32, hasher, max_tokens=16, seed=2))

    # Step 1: admit r0 into the wave (r1 remains waiting due to token budget).
    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 32}

    # Step 2: pause new admissions. Wave must not lock even though r0 is running
    # and r1 is waiting.
    scheduler._pause_state = PauseState.PAUSED_NEW
    _step_and_commit(scheduler)
    assert scheduler._decode_wave_locked is False
    assert scheduler._wave_peak_running == 0

    # Step 3: unpause; r1 must still be admitted into the wave instead of being
    # locked out until r0 drains.
    scheduler._pause_state = PauseState.UNPAUSED
    out3 = _step_and_commit(scheduler)
    assert out3.num_scheduled_tokens == {"r1": 32}


def test_multi_chunk_prefill_holds_completed_prefill_until_wave_fills(
    shared_model_config,
):
    """Multi-chunk prefill exercises has_prefilling and holds completed prefills."""
    # Free blocks = 9 (num_blocks=10 minus null block).
    # r0: 32 prompt + 16 max_tokens -> 3 blocks.
    # r1: 64 prompt + 16 max_tokens -> 5 blocks (2 chunks of 32; 3+5=8 <= 9).
    # r2: 32 prompt + 16 max_tokens -> 3 blocks (8+3=11 > 9, waits for next wave).
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=10,
        max_num_seqs=4,
        max_num_batched_tokens=32,
    )
    scheduler.add_request(_make_real_request("r0", 32, hasher, max_tokens=16, seed=1))
    scheduler.add_request(_make_real_request("r1", 64, hasher, max_tokens=16, seed=2))
    scheduler.add_request(_make_real_request("r2", 32, hasher, max_tokens=16, seed=3))

    # Step 1: admit r0 (completes prefill in 1 chunk).
    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 32}

    # Step 2: hold r0, admit r1 chunk 1 (32 of 64 tokens).
    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r1": 32}
    r1 = next(r for r in scheduler.running if r.request_id == "r1")
    assert r1.is_prefill_chunk is True

    # Step 3: has_prefilling=True with approved_ids=empty (r2 doesn't fit) takes
    # the paused-new continuation path, finishing r1's 2nd chunk while holding r0.
    out3 = _step_and_commit(scheduler)
    assert out3.num_scheduled_tokens == {"r1": 32}
    assert scheduler._decode_wave_locked is False

    # Step 4: wave is full; lock and decode r0+r1 together while r2 waits.
    out4 = _step_and_commit(scheduler)
    assert out4.num_scheduled_tokens == {"r0": 1, "r1": 1}
    assert scheduler._decode_wave_locked is True
    assert [r.request_id for r in scheduler.waiting] == ["r2"]


def test_disjoint_async_placeholder_drains_before_wave_lock(shared_model_config):
    """Held request with an unflushed async placeholder drains before decode."""
    # 7 free blocks: r0 (3) + r1 (3) fit; r2 (3) does not.
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=32,
    )
    for i in range(3):
        scheduler.add_request(
            _make_real_request(f"r{i}", 32, hasher, max_tokens=16, seed=i + 1)
        )

    # Step 1: schedule r0 without resolving output yet (leaves placeholder=1).
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {"r0": 32}
    r0 = next(r for r in scheduler.running if r.request_id == "r0")
    assert r0.num_output_placeholders == 1

    # Step 2: schedule r1 without resolving out1 yet; _prev_step_scheduled_req_ids
    # is now {"r1"} so r0 has a disjoint unflushed placeholder.
    out2 = scheduler.schedule()
    assert out2.num_scheduled_tokens == {"r1": 32}
    assert scheduler._has_unflushed_disjoint_placeholder() is True

    # Step 3: wave is full, but r0's placeholder has not drained yet; scheduler
    # holds decodes and returns an empty step without locking.
    out3 = scheduler.schedule()
    assert out3.num_scheduled_tokens == {}
    assert scheduler._decode_wave_locked is False

    # Flush out1 and out2, then step 4 locks and decodes r0+r1 together.
    for out in (out1, out2):
        req_ids = list(out.num_scheduled_tokens.keys())
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[42] for _ in req_ids],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[None for _ in req_ids],
            ),
        )
    assert scheduler._has_unflushed_disjoint_placeholder() is False
    out4 = _step_and_commit(scheduler)
    assert out4.num_scheduled_tokens == {"r0": 1, "r1": 1}
    assert scheduler._decode_wave_locked is True


def test_cumulative_multi_request_single_step_admission_cap(shared_model_config):
    """Short prompts in one step are capped cumulatively to the wave KV budget."""
    # 7 free blocks; each request needs 16 prompt + 32 max_tokens -> 3 blocks.
    # Token budget (64) and ISL blocks (4) could admit all 4 in one step, but
    # cumulative wave KV budget fits only 2 (6 <= 7, 9 > 7).
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=8,
        max_num_batched_tokens=64,
    )
    for i in range(4):
        scheduler.add_request(
            _make_real_request(f"r{i}", 16, hasher, max_tokens=32, seed=i + 1)
        )

    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 16, "r1": 16}
    assert [r.request_id for r in scheduler.waiting] == ["r2", "r3"]

    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r0": 1, "r1": 1}
    assert scheduler._decode_wave_locked is True
    assert scheduler._wave_peak_running == 2


def test_streaming_input_slot_saturation_suppresses_oversized_fallback(
    shared_model_config, monkeypatch
):
    """Full streaming-input slots suppress oversized fallback without KV warning."""
    warnings: list[tuple] = []
    monkeypatch.setattr(
        prefill_wave_mod.logger,
        "warning_once",
        lambda *args, **kwargs: warnings.append(args),
    )
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=5,
        max_num_seqs=2,
        max_num_batched_tokens=64,
    )
    scheduler.num_waiting_for_streaming_input = 2
    scheduler.add_request(_make_real_request("big", 32, hasher, max_tokens=128, seed=1))

    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {}
    assert [r.request_id for r in scheduler.waiting] == ["big"]
    assert warnings == []


def test_two_wave_straggler_unlock_prefills_next_wave_while_straggler_decodes(
    shared_model_config,
):
    """At 1/4 peak, wave unlocks for wave 2 prefill while stragglers decode & finish."""
    # Free blocks = 12 (num_blocks=13 minus null block).
    # Wave 1: r0 (16+4 -> 2 blocks) + r1,r2,r3 (16+32 -> 3 blocks each = 9) = 11 blocks.
    # Wave 2: w0, w1 (31+16 -> 3 blocks each; 1 straggler + 31 prefill = 32 budget).
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=13,
        max_num_seqs=8,
        max_num_batched_tokens=32,
    )
    scheduler.add_request(_make_real_request("r0", 16, hasher, max_tokens=4, seed=1))
    for i in range(1, 4):
        scheduler.add_request(
            _make_real_request(f"r{i}", 16, hasher, max_tokens=32, seed=i + 1)
        )
    scheduler.add_request(_make_real_request("w0", 31, hasher, max_tokens=16, seed=10))
    scheduler.add_request(_make_real_request("w1", 31, hasher, max_tokens=16, seed=11))

    # Fill wave 1 in two prefill steps (token budget 32).
    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 16, "r1": 16}
    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r2": 16, "r3": 16}

    # Step 3: wave 1 locks at peak 4 and decodes together (r0 gets 2nd token of 4).
    out3 = _step_and_commit(scheduler)
    assert set(out3.num_scheduled_tokens) == {"r0", "r1", "r2", "r3"}
    assert scheduler._decode_wave_locked is True
    assert scheduler._wave_peak_running == 4

    # Finish 3 of 4 requests -> 1 running (1 * 4 <= 4) -> unlocks with r0 straggler.
    for rid in ("r1", "r2", "r3"):
        scheduler.finish_requests(rid, RequestStatus.FINISHED_ABORTED)

    # Step 4: wave 1 unlocks; exempt straggler r0 decodes (3rd token of 4) while
    # w0 prefills in wave 2.
    out4 = _step_and_commit(scheduler)
    assert out4.num_scheduled_tokens == {"r0": 1, "w0": 31}
    assert scheduler._decode_wave_locked is False
    assert scheduler._straggler_req_ids == {"r0"}

    # Step 5: new-wave w0 is held; exempt straggler r0 decodes its 4th (final)
    # token and finishes while w1 prefills in wave 2.
    out5 = _step_and_commit(scheduler)
    assert out5.num_scheduled_tokens == {"r0": 1, "w1": 31}
    assert {r.request_id for r in scheduler.running} == {"w0", "w1"}

    # Step 6: r0 is gone and pruned from _straggler_req_ids; wave 2 decodes together.
    out6 = _step_and_commit(scheduler)
    assert out6.num_scheduled_tokens == {"w0": 1, "w1": 1}
    assert scheduler._straggler_req_ids == set()


def test_long_prefill_token_threshold_approves_multiple_chunked_requests(
    shared_model_config,
):
    """lptt > 0 caps per-request uncached tokens so multiple chunked prompts fit."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=32,
        max_num_seqs=4,
        max_num_batched_tokens=32,
        long_prefill_token_threshold=16,
    )
    for i in range(3):
        scheduler.add_request(
            _make_real_request(f"r{i}", 48, hasher, max_tokens=16, seed=i + 1)
        )

    # Without lptt capping uncached tokens from 48 -> 16, the loop would stop
    # after r0 (48 >= 32) and only admit r0. With lptt=16, r0 + r1 use 16 + 16
    # = 32 tokens and both are admitted in step 1 while r2 stays waiting.
    out = _step_and_commit(scheduler)
    assert out.num_scheduled_tokens == {"r0": 16, "r1": 16}
    assert [r.request_id for r in scheduler.waiting] == ["r2"]


def test_prefix_cache_hit_reduces_wave_kv_and_token_budget(shared_model_config):
    """Shared prefix cache hits let requests fit both wave KV and token budgets."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=10,
        max_num_seqs=4,
        max_num_batched_tokens=32,
        enable_prefix_caching=True,
    )
    # Step 1-2: prefill r0 (48 prompt tokens = 3 blocks, 16 max_tokens = 1
    # decode block) across two 32/16-token chunks so its 32-token (2-block)
    # prefix is pinned in the prefix cache while r0 is held in the filling wave.
    prefix_tokens = list(range(1000, 1032))
    r0 = Request(
        request_id="r0",
        prompt_token_ids=prefix_tokens + list(range(2000, 2016)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )
    scheduler.add_request(r0)
    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 32}
    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r0": 16}

    # Now r0 holds 3 blocks (6 free blocks remain, 1 reserved for r0's decode,
    # leaving 5 blocks of wave headroom). Two waiting requests r1 and r2 share
    # r0's 32-token cached prefix plus 16 uncached prompt tokens and 16
    # max_tokens each:
    # - With prefix_hit: each uses 16 uncached tokens (16 + 16 = 32 <= 32) and
    #   2 new blocks (2 + 2 = 4 <= 5), so one step admits both r1 and r2.
    # - Without `- hit_tokens` on token counting: r1 alone would consume all 32
    #   tokens (48 >= 32), leaving r2 waiting.
    for rid, base in (("r1", 2100), ("r2", 2200)):
        scheduler.add_request(
            Request(
                request_id=rid,
                prompt_token_ids=prefix_tokens + list(range(base, base + 16)),
                sampling_params=SamplingParams(max_tokens=16),
                pooling_params=None,
                block_hasher=hasher,
            )
        )

    out3 = _step_and_commit(scheduler)
    assert out3.num_scheduled_tokens == {"r1": 16, "r2": 16}
    assert list(scheduler.waiting) == []


def test_schedule_paused_new_does_not_drain_kv_holding_waiting(shared_model_config):
    """_schedule_paused_new empties kv_holding_waiting so PAUSED_NEW cannot admit it."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    # r0 fills 4 wave blocks (3 prompt + 1 decode); r_held needs 4 wave blocks
    # while only 3 remain after r0 is admitted, so r_held cannot enter the wave.
    r0 = _make_real_request("r0", 48, hasher, max_tokens=16, seed=1)
    r_held = _make_real_request("r_held", 48, hasher, max_tokens=16, seed=2)
    scheduler.add_request(r0)
    scheduler.add_request(r_held)

    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 48}

    # Step 2 locks the wave (r_held cannot fit) and decodes r0.
    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r0": 1}
    assert scheduler._decode_wave_locked is True

    # Move r_held into kv_holding_waiting (simulating an aborted/resumed
    # streaming request). During the next locked decode step (_schedule_paused_new),
    # vLLM's PAUSED_NEW would drain kv_holding_waiting unless cleared & restored.
    scheduler.waiting.remove_request(r_held)
    scheduler.kv_holding_waiting.add_request(r_held)

    out3 = _step_and_commit(scheduler)
    assert out3.num_scheduled_tokens == {"r0": 1}
    assert [r.request_id for r in scheduler.kv_holding_waiting] == ["r_held"]
    assert [r.request_id for r in scheduler.running] == ["r0"]


def test_prefill_schedule_interval_sets_prefill_capacity_bound(shared_model_config):
    """With prefill_schedule_interval > 1 a held wave still admits the next prefill."""
    scheduler, hasher = _build_real_scheduler(
        shared_model_config,
        num_blocks=16,
        max_num_seqs=4,
        max_num_batched_tokens=32,
        prefill_schedule_interval=2,
    )
    scheduler.add_request(_make_real_request("r0", 32, hasher, max_tokens=16, seed=1))
    scheduler.add_request(_make_real_request("r1", 16, hasher, max_tokens=16, seed=2))

    # Step 1: r0 uses the whole 32-token budget and finishes its prefill.
    out1 = _step_and_commit(scheduler)
    assert out1.num_scheduled_tokens == {"r0": 32}

    # Step 2: r0 is a decode the wave holds, one step after a prefill step. The
    # local prefill cadence would defer r1 here, and since the wave holds r0 no
    # token would be scheduled on this or any later step. With
    # prefill_capacity_bound set, r1 is admitted.
    out2 = _step_and_commit(scheduler)
    assert out2.num_scheduled_tokens == {"r1": 16}

    # Step 3: the wave decodes together.
    out3 = _step_and_commit(scheduler)
    assert out3.num_scheduled_tokens == {"r0": 1, "r1": 1}
