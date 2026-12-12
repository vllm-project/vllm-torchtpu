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

"""TPU_PREFIX_AWARE_RANK_WITH_TIER: the waiting queue counts a prompt's
prefix in the KV connector's tier as cached, as admission does."""

import json
import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.kv_offload.base import LookupResult, make_offload_key
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

BLOCK = 16
HASHES_PER_CHUNK = 4
CHUNK = BLOCK * HASHES_PER_CHUNK

init_none_hash(sha256)
_HASHER = get_request_block_hasher(BLOCK, sha256)


class FakeTier:
    """The parts of an offloading connector's scheduler side the ranking
    reads: its request states, its groups and its directory."""

    def __init__(self, stored_chunks: dict[str, int], sliding_window=None, eagle=False):
        self.stored_chunks = stored_chunks
        self.config = SimpleNamespace(
            kv_group_configs=[
                SimpleNamespace(
                    group_idx=0,
                    tokens_per_chunk=CHUNK,
                    hashes_per_chunk=HASHES_PER_CHUNK,
                    sliding_window_size_in_chunks=sliding_window,
                    is_eagle_group=eagle,
                )
            ]
        )
        self._req_status = {
            request_id: SimpleNamespace(req_context=request_id)
            for request_id in stored_chunks
        }
        self.lookups = 0
        self.manager = SimpleNamespace(lookup=self._lookup)

    def _lookup(self, key, req_context):
        self.lookups += 1
        request_id, index = key[:-4].decode().rsplit(":", 1)
        index = int(index)
        chunk = (index + 1) // HASHES_PER_CHUNK - 1
        if chunk < self.stored_chunks[request_id]:
            return LookupResult.HIT
        return LookupResult.MISS


def request(
    request_id: str,
    num_tokens: int,
    arrival_time: float,
    skip_reading_prefix_cache: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        num_output_tokens=0,
        arrival_time=arrival_time,
        num_preemptions=0,
        num_computed_tokens=0,
        status=RequestStatus.WAITING,
        skip_reading_prefix_cache=skip_reading_prefix_cache,
        block_hashes=[f"{request_id}:{i}".encode() for i in range(num_tokens // BLOCK)],
    )


def scheduler(
    requests: list[SimpleNamespace],
    hbm_tokens: dict[str, int],
    tier: FakeTier | None,
) -> PrefixAwareScheduler:
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    queue = FCFSRequestQueue()
    for r in requests:
        queue.add_request(r)
    s.waiting = queue
    s.skipped_waiting = FCFSRequestQueue()
    s.policy = SchedulingPolicy.FCFS
    s.WINDOW = 64
    s.block_size = BLOCK
    s._paw_n = 0
    s._paw_cold_tokens = 0
    s._paw_prompt_tokens = 0
    s._paw_scoring_broken = False
    s._init_tier_warmth(False)
    s._init_aging(0.0)
    s._uncached_by_request = {}
    s._tier = tier
    s._tier_prefix_by_request = {}

    by_hashes = {id(r.block_hashes): r.request_id for r in requests}
    coordinator = MagicMock()
    coordinator.find_longest_cache_hit.side_effect = lambda hashes, max_len: (
        {},
        hbm_tokens.get(by_hashes.get(id(hashes)), 0),
        0,
    )
    kvm = MagicMock()
    kvm.prefix_cache_lookup_enabled.side_effect = (
        lambda r: not r.skip_reading_prefix_cache
    )
    kvm.coordinator = coordinator
    s.kv_cache_manager = kvm
    return s


def returning_turn_and_short_prompt():
    returning = request("returning", 100 * CHUNK, arrival_time=0.0)
    short = request("short", 4 * CHUNK, arrival_time=1.0)
    return [returning, short], {"returning": 98, "short": 0}


def test_a_turn_whose_prefix_is_in_the_tier_ranks_as_cached():
    requests, stored = returning_turn_and_short_prompt()
    s = scheduler(requests, {}, FakeTier(stored))
    s._promote_warmest(s.waiting)
    assert s.waiting.peek_request().request_id == "returning"
    assert s._prefix_warmth(requests[0]) == 98 * CHUNK


def test_off_a_turn_whose_prefix_is_in_the_tier_ranks_as_uncached():
    requests, _ = returning_turn_and_short_prompt()
    s = scheduler(requests, {}, None)
    s._promote_warmest(s.waiting)
    assert s.waiting.peek_request().request_id == "short"
    assert s._prefix_warmth(requests[0]) == 0


def test_the_tier_extends_a_chunk_aligned_hbm_prefix():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    s = scheduler([r], {"r": 3 * CHUNK}, FakeTier({"r": 7}))
    assert s._prefix_warmth(r) == 7 * CHUNK


def test_an_hbm_prefix_ending_inside_a_chunk_reads_no_tier():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    tier = FakeTier({"r": 7})
    s = scheduler([r], {"r": 3 * CHUNK + BLOCK}, tier)
    assert s._prefix_warmth(r) == 3 * CHUNK + BLOCK
    assert tier.lookups == 0


def test_a_tier_hit_shorter_than_one_chunk_past_the_hbm_prefix_counts_nothing():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    s = scheduler([r], {"r": 3 * CHUNK}, FakeTier({"r": 3}))
    assert s._prefix_warmth(r) == 3 * CHUNK


def test_a_flagged_drafter_group_drops_its_last_tier_chunk():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    s = scheduler([r], {}, FakeTier({"r": 6}, eagle=True))
    assert s._prefix_warmth(r) == 5 * CHUNK


def test_the_raiden_store_is_read_with_one_side_effect_free_probe():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    probes = []
    tier = FakeTier({"r": 9})
    tier.manager = SimpleNamespace(
        lookup=lambda key, ctx: pytest.fail("the probe replaces per-key lookups"),
        probe_warm_chunks=lambda keys: probes.append(list(keys)) or 6,
    )
    s = scheduler([r], {"r": CHUNK}, tier)
    assert s._prefix_warmth(r) == 7 * CHUNK
    assert probes == [
        [
            make_offload_key(r.block_hashes[(chunk + 1) * HASHES_PER_CHUNK - 1], 0)
            for chunk in range(1, 9)
        ]
    ]


def test_a_tier_shorter_than_the_hbm_prefix_keeps_the_hbm_prefix():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    s = scheduler([r], {"r": 5 * CHUNK}, FakeTier({"r": 2}))
    assert s._prefix_warmth(r) == 5 * CHUNK


def test_the_tier_never_counts_the_last_prompt_token():
    r = request("r", 4 * CHUNK, arrival_time=0.0)
    s = scheduler([r], {}, FakeTier({"r": 4}))
    assert s._look_up_uncached(r) == CHUNK


def test_the_tier_is_read_once_per_stay_in_the_queue():
    requests, stored = returning_turn_and_short_prompt()
    tier = FakeTier(stored)
    s = scheduler(requests, {}, tier)
    s._promote_warmest(s.waiting)
    lookups = tier.lookups
    s._promote_warmest(s.waiting)
    s._look_up_uncached(requests[0])
    assert lookups > 0 and tier.lookups == lookups
    s.waiting.remove_request(requests[0])
    s._forget_requests_that_left_waiting()
    assert set(s._tier_prefix_by_request) == {"short"}


def test_a_prompt_that_skips_the_prefix_cache_reads_no_tier():
    r = request("r", 10 * CHUNK, arrival_time=0.0, skip_reading_prefix_cache=True)
    tier = FakeTier({"r": 9})
    s = scheduler([r], {}, tier)
    assert s._look_up_uncached(r) == r.num_tokens
    assert tier.lookups == 0


def test_a_request_the_connector_does_not_know_reads_no_tier():
    r = request("r", 10 * CHUNK, arrival_time=0.0)
    tier = FakeTier({})
    s = scheduler([r], {}, tier)
    assert s._look_up_uncached(r) == r.num_tokens


def test_the_lookup_keys_are_the_connectors_chunk_keys():
    r = request("r", 3 * CHUNK, arrival_time=0.0)
    keys = []
    tier = FakeTier({"r": 3})
    tier.manager = SimpleNamespace(
        lookup=lambda key, ctx: keys.append(key) or LookupResult.HIT
    )
    s = scheduler([r], {}, tier)
    s._look_up_uncached(r)
    assert keys == [
        make_offload_key(r.block_hashes[HASHES_PER_CHUNK - 1], 0),
        make_offload_key(r.block_hashes[2 * HASHES_PER_CHUNK - 1], 0),
    ]


def test_the_tier_is_found_among_a_multi_connectors_children():
    tier = FakeTier({})
    tier.__class__ = type("Tier", (FakeTier, OffloadingConnectorScheduler), {})
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s.connector = SimpleNamespace(
        _connectors=[
            SimpleNamespace(connector_scheduler=SimpleNamespace()),
            SimpleNamespace(connector_scheduler=tier),
        ]
    )
    assert s._connector_tier() is tier


@pytest.mark.parametrize("connector", [None, SimpleNamespace()])
def test_ranking_with_the_tier_needs_an_offloading_connector(connector):
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s.connector = (
        None if connector is None else SimpleNamespace(connector_scheduler=connector)
    )
    with pytest.raises(NotImplementedError, match="offloading KV connector"):
        s._connector_tier()


def short_prompts_first(tier: FakeTier | None) -> PrefixAwareScheduler:
    returning = request("returning", 100 * CHUNK, arrival_time=0.0)
    s = scheduler([returning], {}, tier)
    s.short_prompt_tokens = 4 * CHUNK
    s.shorts_take_oldest_chunk = True
    s.scheduler_config = SimpleNamespace(long_prefill_token_threshold=2 * CHUNK)
    s._pause_state = PauseState.UNPAUSED
    s.running = []
    s.max_num_running_reqs = 4
    s.num_waiting_for_streaming_input = 0
    return s


def test_a_turn_whose_prefix_is_in_the_tier_counts_as_a_short_prompt():
    s = short_prompts_first(FakeTier({"returning": 98}))
    assert s._short_waiting_chunks() == [2 * CHUNK]
    assert s._has_short_prompts()


def test_off_a_turn_whose_prefix_is_in_the_tier_counts_as_a_long_prompt():
    s = short_prompts_first(None)
    assert s._short_waiting_chunks() == []
    assert not s._has_short_prompts()


def test_preempted_request_with_output_tokens_counts_tier_prefix():
    r = request("r", 10 * CHUNK + 3, arrival_time=0.0)
    r.num_prompt_tokens = 10 * CHUNK
    r.num_output_tokens = 3
    r.status = RequestStatus.PREEMPTED
    s = scheduler([r], {}, FakeTier({"r": 9}))
    assert s._uncached_prompt_waiting_tokens(r) == CHUNK


def test_released_held_prompt_reprobes_tier_after_carrier_bridges_hbm():
    """When a prompt held behind a running shared-prefix prefill is released
    with a chunk-aligned HBM hit, its tier continuation from the new HBM end
    is probed anew instead of keeping a pre-bridge tier prefix."""
    tokens = _prompt(99, 10 * CHUNK)
    child = _real_request("child", tokens)
    hbm = {"child": BLOCK}  # initially unaligned inside chunk 0 -> tier skipped
    warm_keys = {
        make_offload_key(child.block_hashes[(c + 1) * HASHES_PER_CHUNK - 1], 0)
        for c in range(9)
    }
    tier = _TierSchedulerStub(warm_keys, HASHES_PER_CHUNK, CHUNK)
    tier._req_status["child"] = SimpleNamespace(req_context="child")
    s = scheduler([child], hbm, tier)
    s.hash_block_size = BLOCK
    s._pause_state = PauseState.UNPAUSED
    s._carriers = set()
    s._held_last_step = set()
    parent = SimpleNamespace(
        request_id="parent",
        is_prefill_chunk=True,
        num_computed_tokens=BLOCK,
        block_hashes=list(child.block_hashes[: 4 * HASHES_PER_CHUNK]),
    )
    s.running = [parent]

    # Step 1: child is held behind parent; unaligned HBM prefix recorded 0 tier chunks.
    held = s._hold_prompts_behind_running_prefixes()
    assert [r.request_id for r in held] == ["child"]
    assert tier.probes == 0
    s.waiting.prepend_request(child)

    # Step 2: parent finishes 4 chunks into HBM -> child is released and sees
    # chunks 4..8 in tier!
    s.running = []
    hbm["child"] = 4 * CHUNK
    assert s._hold_prompts_behind_running_prefixes() == []
    assert s._look_up_uncached(child) == CHUNK
    assert tier.probes == 1


# --- End-to-end PrefixAwareScheduler integration with MAX_LONG_RUNNING / STEP_FILL ---


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama-rank-with-tier")
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_hidden_layers": 1,
                "vocab_size": 32000,
                "max_position_embeddings": 262144,
                "torch_dtype": "bfloat16",
            }
        )
    )
    return str(path)


def _prompt(seed: int, num_tokens: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1, 30_000) for _ in range(num_tokens)]


def _real_request(req_id: str, tokens: list[int]) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
        pooling_params=None,
        block_hasher=_HASHER,
    )


class _TierSchedulerStub(OffloadingConnectorScheduler):
    """Minimal OffloadingConnectorScheduler stub backed by probe_warm_chunks."""

    def __init__(self, warm_keys: set[bytes], hashes_per_chunk: int, chunk_tokens: int):
        self.warm_keys = warm_keys
        self.config = SimpleNamespace(
            kv_group_configs=[
                SimpleNamespace(
                    group_idx=0,
                    tokens_per_chunk=chunk_tokens,
                    hashes_per_chunk=hashes_per_chunk,
                    sliding_window_size_in_chunks=None,
                    is_eagle_group=False,
                )
            ]
        )
        self._req_status: dict[str, SimpleNamespace] = {}
        self.probes = 0
        self.manager = SimpleNamespace(probe_warm_chunks=self._probe)

    def _probe(self, keys):
        self.probes += 1
        warm = 0
        for key in keys:
            if key not in self.warm_keys:
                break
            warm += 1
        return warm


class _ConnectorStub:
    supports_divergent_local_hybrid_hits = False
    requires_kv_delivery = False

    def __init__(self, tier_sched: _TierSchedulerStub, matched_by_req: dict[str, int]):
        self.connector_scheduler = tier_sched
        self._matched = matched_by_req

    def bind_gpu_block_pool(self, block_pool) -> None:
        pass

    def on_new_request(self, req: Request) -> None:
        self.connector_scheduler._req_status[req.request_id] = SimpleNamespace(
            req_context=req.request_id
        )

    def get_num_new_matched_tokens(
        self, req: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        target = self._matched.get(req.request_id, 0)
        ext = max(target - num_computed_tokens, 0)
        return ext, ext > 0

    def update_state_after_alloc(self, req: Request, blocks, num_ext: int) -> None:
        pass

    def build_connector_meta(self, scheduler_output):
        return None

    def update_connector_output(self, connector_output) -> None:
        pass

    def has_pending_push_work(self) -> bool:
        return False

    def get_kv_connector_stats(self):
        return None

    def take_events(self):
        return ()

    def request_finished(self, req: Request, block_ids):
        self.connector_scheduler._req_status.pop(req.request_id, None)
        return False, None

    def request_finished_all_groups(self, req: Request, block_ids):
        self.connector_scheduler._req_status.pop(req.request_id, None)
        return False, None


def _build_full_scheduler(
    model_dir: str,
    monkeypatch: pytest.MonkeyPatch,
    connector: _ConnectorStub,
    *,
    rank_with_tier: bool = True,
    tier_warmth: bool = False,
    short_prompts: str = "first",
    short_tokens: int = 2048,
    max_long_running: int = 1,
    long_tokens: int = 8192,
    step_fill: bool = True,
) -> PrefixAwareScheduler:
    monkeypatch.setenv(
        "TPU_PREFIX_AWARE_RANK_WITH_TIER", "1" if rank_with_tier else "0"
    )
    monkeypatch.setenv("TPU_PREFIX_AWARE_TIER_WARMTH", "1" if tier_warmth else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", short_prompts)
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_TOKENS", str(short_tokens))
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK", "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", str(max_long_running))
    monkeypatch.setenv("TPU_PREFIX_AWARE_LONG_TOKENS", str(long_tokens))
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1" if step_fill else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "1")
    monkeypatch.setenv("VLLM_TPU_FOLLOW_SHARED_PREFIX", "1")

    model_config = ModelConfig(
        model=model_dir,
        dtype="bfloat16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=262144,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        policy="fcfs",
        max_model_len=262144,
        long_prefill_token_threshold=2048,
        enable_chunked_prefill=True,
        async_scheduling=True,
        is_encoder_decoder=False,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.num_gpu_blocks = 30_000
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        device_config=DeviceConfig(device="cpu"),
    )
    vllm_config.compilation_config.compile_sizes = [16, 512, 1024, 2048, 4096]
    kv_cache_config = KVCacheConfig(
        num_blocks=30_000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    monkeypatch.setattr(
        "vllm.v1.core.sched.scheduler.get_kv_transfer_group",
        lambda: connector,
        raising=False,
    )
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    # Attach connector via Scheduler.__init__ hook by patching KVConnectorFactory
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.factory.KVConnectorFactory.create_connector",
        lambda config, role, kv_cache_config=None: connector,
    )
    from vllm.config import KVTransferConfig

    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
    )
    s = PrefixAwareScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
        log_stats=True,
    )
    return s


def test_rank_with_tier_refuses_tier_warmth_together(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
):
    tier_sched = _TierSchedulerStub(set(), 256, 4096)
    conn = _ConnectorStub(tier_sched, {})
    with pytest.raises(NotImplementedError, match="TPU_PREFIX_AWARE_TIER_WARMTH"):
        _build_full_scheduler(
            model_dir, monkeypatch, conn, rank_with_tier=True, tier_warmth=True
        )


def test_rank_with_tier_works_with_max_long_running_step_fill_and_abort(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
):
    """With TPU_PREFIX_AWARE_RANK_WITH_TIER=1, MAX_LONG_RUNNING=1, LONG_TOKENS=8192,
    SHORT_TOKENS=2048, and STEP_FILL=1:
    - A returning 40,960-token turn with 38,912 tokens in the tier (2,048 uncached)
      counts as short (<= 2,048) and non-long (<= 8,192), bypasses queued long
      prefills, starts its async KV load, and runs beside L0.
    - Under STEP_FILL=1 on L0's final tail chunk, a tier-long turn (16,384 uncached)
      ranks ahead of a cold 40,960-token prompt and takes the tail slot.
    - Aborting a waiting request cleans up _tier_prefix_by_request.
    """
    chunk_tokens = 4096
    hashes_per_chunk = chunk_tokens // BLOCK
    tier_short = _real_request("tier_short", _prompt(10, 40_960))
    # 9 chunks = 36,864 tokens in tier + 2,048 tokens in HBM? Let's put 9 chunks in tier
    # on a 38,912-token prompt -> 36,864 in tier, 2,048 uncached (<= SHORT_TOKENS=2048)!
    tier_short = _real_request("tier_short", _prompt(10, 38_912))
    tier_long = _real_request("tier_long", _prompt(11, 40_960))
    cold_long = _real_request("cold_long", _prompt(12, 40_960))
    aborted_req = _real_request("aborted_req", _prompt(13, 40_960))

    warm_keys = {
        make_offload_key(tier_short.block_hashes[(c + 1) * hashes_per_chunk - 1], 0)
        for c in range(9)
    } | {
        make_offload_key(tier_long.block_hashes[(c + 1) * hashes_per_chunk - 1], 0)
        for c in range(6)
    }
    tier_sched = _TierSchedulerStub(warm_keys, hashes_per_chunk, chunk_tokens)
    conn = _ConnectorStub(
        tier_sched,
        {"tier_short": 36_864, "tier_long": 24_576},
    )
    sched = _build_full_scheduler(
        model_dir,
        monkeypatch,
        conn,
        rank_with_tier=True,
        tier_warmth=False,
        short_prompts="first",
        short_tokens=2048,
        max_long_running=1,
        long_tokens=8192,
        step_fill=True,
    )

    def step_sync(done_recv: set[str] | None = None) -> dict[str, int]:
        out = sched.schedule()
        req_ids = list(out.num_scheduled_tokens)
        sampled = [[] if sched.requests[r].is_prefill_chunk else [7] for r in req_ids]
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index={r: i for i, r in enumerate(req_ids)},
                sampled_token_ids=sampled,
                kv_connector_output=(
                    KVConnectorOutput(finished_recving=done_recv) if done_recv else None
                ),
            ),
        )
        return dict(out.num_scheduled_tokens)

    # L0 = 19,000 tokens: Step 1 computes 4096 -> 14,904 left (> 8192, holds long slot).
    sched.add_request(_real_request("L0", _prompt(14, 19_000)))
    assert step_sync() == {"L0": 4096}

    sched.add_request(cold_long)
    sched.add_request(tier_long)
    sched.add_request(aborted_req)
    sched.add_request(tier_short)

    # Step 2: tier_short (2,048 uncached <= 2,048 short & <= 8,192 non-long) is NOT
    # withheld by MAX_LONG_RUNNING=1 and initiates async KV load into skipped_waiting!
    s2 = step_sync(done_recv={"tier_short"})
    assert s2 == {"L0": 2048}
    assert [r.request_id for r in sched.skipped_waiting] == ["tier_short"]

    # Abort aborted_req while waiting -> _tier_prefix_by_request cleaned up immediately!
    assert "aborted_req" in sched._tier_prefix_by_request
    sched.finish_requests("aborted_req", RequestStatus.FINISHED_ABORTED)
    assert "aborted_req" not in sched._tier_prefix_by_request

    # Step 3: tier_short's async KV load finished -> runs its 2,048 uncached tokens
    # immediately beside L0 while tier_long & cold_long stay withheld!
    s3 = step_sync()
    assert s3 == {"L0": 2048, "tier_short": 2048}
    assert "tier_short" not in sched.requests

    # Step 4 & 5: L0 computes 4,096 each step (10,808 -> 6,712 -> 2,616 remaining).
    assert step_sync() == {"L0": 4096}
    assert step_sync() == {"L0": 4096}

    # Step 6: L0 finishes its 2,616 tail tokens, leaving 1,480 token budget for the
    # waiting loop -> tier_long (16,384 uncached) ranks ahead of cold_long (40,960
    # uncached) and starts its async KV load first!
    s6 = step_sync()
    assert s6 == {"L0": 2616}
    assert tier_long.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert cold_long.status == RequestStatus.WAITING
