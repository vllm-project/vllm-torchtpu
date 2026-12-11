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
"""Host time the pipeline chunk scheduler adds to each step, on a replay.

Builds a ``TpuPipelineChunkScheduler`` over a stub base ``__init__`` on a real
vLLM ``KVCacheManager`` shaped like a Qwen3.5-397B-A17B PP8 prefill leg (one
full-attention and three Mamba "align" groups, 2,176-token blocks, 128-token
prefix hashes, 8,675 blocks), with the prefix-cache patches an engine applies
at start. It fills the waiting queue with 150 and 600 requests from
multi-turn conversations (prompts of 1K to 131K tokens). About 60% of the
conversations get their prefix cached, the sort window's first, as long as
the cached prefixes fit in 80% of the pool, so none is evicted during the
run; the run fails if fewer than 40% of the sort window's requests hit the
cache at its start or its end. On each of 20 steps it times what the
scheduler runs before vLLM's own waiting loop: the waiting-queue sort, the
warmest-first promotion and the pending-work estimate of the step limit.
It then times the local prefix-hit lookup (``_get_local_prefix_cache_hit``)
of the first ``--examined`` waiting requests (8 by default). vLLM's waiting
loop reads ``kv_holding_waiting`` (requests holding KV blocks, such as async
loads) before ``waiting``, and the promotion returns that queue when it is
not empty; the benchmark leaves it empty, so these are the requests the loop
looks at first. The loop stops earlier when the step's token budget runs out
and looks at more when requests are deferred. vLLM's waiting loop is not
timed otherwise. Between steps it caches a new prefix,
so the prefix-hit memo works under cache changes.

Configurations: ``main`` (no option), ``quadratic`` (``quadratic_cost``),
``entries`` (``quadratic_cost``, ``prefix_aware`` and
``paw_aging_tok_per_s: 3000``, as the validation entries' prefill legs run)
and ``divergent``, the entries' options with a KV connector that reports
divergent local hybrid hits, as ``producer_divergent_hits`` does. In
``divergent`` the Mamba groups keep only the first block's state of each
cached prefix (block pressure can evict the others), so every returning
request's full-attention hit runs deeper than its recurrent one; the memo
does not serve these lookups, and each one runs vLLM's connector lookup,
the reconciled lookup and the Raiden offloading scheduler's resolver. Its
sort, promotion and pending-work estimate also count that scheduler's
host-tier estimate (``estimate_external_hit_tokens``), as a prefill leg's
multi-connector offers it; the estimates per step are reported. The
resolver runs upstream's lookup through ``RaidenOffloadingManager`` over an
in-memory stand-in for Raiden's store, which holds every cached prefix's
full-attention chunks and no recurrent state: the worst case, where each
resolution probes every block between the two hits and finds nothing. The
real store's own cost per lookup is not included; the store lookups per step
are reported so that it can be added.
It needs no accelerator: it runs on the host CPU, with JAX on CPU.

Usage:
  JAX_PLATFORMS=cpu python scripts/benchmark_pp_chunk_scheduler_host_time.py
  JAX_PLATFORMS=cpu python scripts/benchmark_pp_chunk_scheduler_host_time.py \
      --waiting 600 --steps 20 --json out.json
  JAX_PLATFORMS=cpu python scripts/benchmark_pp_chunk_scheduler_host_time.py \
      --configs entries divergent --examined 32
"""

from __future__ import annotations

import argparse
import enum
import json
import random
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.kv_offload.base import OffloadingKVEventsConfig, make_offload_key
from vllm.v1.request import Request

import vllm_torchtpu
from vllm_torchtpu.core import prefix_change_log
from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.pp_chunks import StepCostModel
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

BLOCK = 2176
HASH_BLOCK = 128
NUM_BLOCKS = 8675
MAX_MODEL_LEN = 262144
BUCKETS = [2176, 4352, 6528, 8192]
# One full-attention and three Mamba groups; caching a prompt keeps a block
# per BLOCK tokens in each.
NUM_GROUPS = 4
# The requests the waiting-queue sort orders.
SORT_WINDOW = TpuPipelineChunkScheduler._PAW_SORT_WINDOW
# The cached conversation prefixes fill at most this share of the pool; the
# rest takes the prefixes cached between steps without evicting them.
SEED_POOL_SHARE = 0.8
# The share of the sort window that must hit the cache, at the start and at
# the end of a run, for the run to count. About 60% of the conversations are
# cached, and a prefix shorter than one block (1,024 tokens) cannot hit, so
# about half of the window hits.
MIN_WINDOW_HIT_RATE = 0.4
CONFIGS = {
    "main": {},
    "quadratic": {"quadratic_cost": True},
    "entries": {
        "quadratic_cost": True,
        "prefix_aware": True,
        "paw_aging_tok_per_s": 3000,
    },
    # The entries' options; run() adds the connector that reports divergent
    # hits (DIVERGENT).
    "divergent": {
        "quadratic_cost": True,
        "prefix_aware": True,
        "paw_aging_tok_per_s": 3000,
    },
}
# The configurations whose KV connector reports divergent local hybrid hits.
DIVERGENT = {"divergent"}
# The options the validation entries' prefill legs give the offloading child.
OFFLOAD_OPTIONS = {"host_tier_recency": True, "max_async_loads": 16}


def _kv_cache_config(mamba_shapes: tuple = (1, 1)) -> KVCacheConfig:
    """The KV cache groups. The manager never sizes a Mamba page; the
    offloading scheduler does, so it passes one shape per state tensor."""
    mamba = MambaSpec(
        block_size=BLOCK,
        shapes=mamba_shapes,
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    attention = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], attention),
            KVCacheGroupSpec(["m0"], mamba),
            KVCacheGroupSpec(["m1"], mamba),
            KVCacheGroupSpec(["m2"], mamba),
        ],
    )


def _manager() -> KVCacheManager:
    return KVCacheManager(
        _kv_cache_config(),
        max_model_len=MAX_MODEL_LEN,
        scheduler_block_size=BLOCK,
        hash_block_size=HASH_BLOCK,
        enable_caching=True,
        use_eagle=True,
    )


def _request(request_id: str, token_ids: list[int], arrival: float) -> Request:
    params = SamplingParams(max_tokens=64)
    params.update_from_generation_config({}, eos_token_id=1_000_000_000)
    request = Request(
        request_id=request_id,
        prompt_token_ids=list(token_ids),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )
    request.arrival_time = arrival
    return request


def _cache_prompt(kvm: KVCacheManager, request_id: str, token_ids: list[int]):
    """Prefills ``token_ids`` one block per step, as the scheduler's
    Mamba-aligned chunks do, then frees them: cached and free."""
    request = _request(request_id, token_ids, time.time())
    blocks, num_hit, _ = kvm.get_computed_blocks(request)
    done = 0
    while done < request.num_tokens:
        chunk = min(BLOCK, request.num_tokens - done)
        if done == 0:
            allocated = kvm.allocate_slots(request, chunk, num_hit, blocks)
        else:
            allocated = kvm.allocate_slots(request, chunk)
        if allocated is None:
            break
        done += chunk
        request.num_computed_tokens = done
        kvm.new_step_starts()
    kvm.free(request)


def _diverge(kvm: KVCacheManager, cached: list[tuple[str, list[int]]]) -> None:
    """Evicts each cached prefix's Mamba states past its first block, deepest
    first, as block pressure can: its full-attention hit then runs deeper
    than its recurrent one, and vLLM's connector lookup reports the hit
    diverged."""
    for request_id, token_ids in cached:
        request = _request(request_id, token_ids, time.time())
        while True:
            computed, hits = kvm.coordinator.find_longest_cache_hit_per_group(
                request.block_hashes, request.num_tokens - 1
            )
            deepest = {
                computed[group][-1].block_id
                for group in range(1, NUM_GROUPS)
                if hits[group] > BLOCK
            }
            if not deepest:
                break
            kvm.block_pool.evict_blocks(deepest)


class _HostStatus(enum.Enum):
    """The block statuses RaidenOffloadingManager reads from the store."""

    INIT = 0
    REMOTE = 1
    HOST = 2
    HBM = 3
    HOST_AND_HBM = 4
    SHARED_STORAGE = 5


_HOST_BLOCK = SimpleNamespace(status=_HostStatus.HOST, device_block_id=-1)


class _HostTier:
    """An in-memory stand-in for Raiden's KVCacheStore under the real
    RaidenOffloadingManager: host-resident entries by sub-hash, answered up
    to the first miss as the store answers. It counts the lookups; the real
    store's own cost per lookup is not modeled."""

    def __init__(self):
        self.entries: set[bytes] = set()
        self.raiden_id = object()
        self.lookups = 0

    def lookup(self, block_hashes, enable_global=False, pin_found=True):
        self.lookups += 1
        found = []
        for block_hash in block_hashes:
            if block_hash not in self.entries:
                break
            found.append((block_hash, _HOST_BLOCK))
        return found

    def set_eviction_callback(self, callback) -> None:
        pass


def _offload_scheduler(host: _HostTier) -> TPURaidenOffloadingScheduler:
    """The Raiden offloading connector's scheduler side over ``host``, with
    the prefill legs' options: one-block chunks (a hybrid model's device
    block is one store entry) and HASH_BLOCK-token hashes, so partial tails
    are on."""
    groups = [
        SimpleNamespace(
            group_id=group,
            tokens_per_block=BLOCK,
            sliding_window_size_in_chunks=None if group == 0 else 1,
        )
        for group in range(NUM_GROUPS)
    ]
    manager = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=NUM_BLOCKS,
        offload_logical_blocks_capacity=NUM_BLOCKS,
        device_block_size_factor=1,
        world_size=8,
        raiden_controller_port=0,
        raiden_job_name="benchmark",
        store=host,
        store_types=SimpleNamespace(BlockStatus=_HostStatus, RaidenBlockId=object),
    )
    spec = SimpleNamespace(
        config=SimpleNamespace(groups=groups),
        blocks_per_chunk=1,
        tokens_per_block=[BLOCK] * NUM_GROUPS,
        tokens_per_hash=HASH_BLOCK,
        offload_prompt_only=False,
        extra_config=dict(OFFLOAD_OPTIONS),
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda: manager,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None, enable_prefix_caching=True
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(world_size=8, decode_context_parallel_size=1),
    )
    return TPURaidenOffloadingScheduler(spec, vllm_config, _kv_cache_config(((1, 1),)))


def _seed_host_tier(host: _HostTier, cached: list[tuple[str, list[int]]]) -> None:
    """The full-attention chunks of every cached prefix, and no recurrent
    state, in the host tier."""
    per_chunk = BLOCK // HASH_BLOCK
    for request_id, token_ids in cached:
        request = _request(request_id, token_ids, time.time())
        for chunk in range(len(token_ids) // BLOCK):
            block_hash = request.block_hashes[(chunk + 1) * per_chunk - 1]
            # The store entry of a one-entry block: the offload key and its
            # entry index (RaidenOffloadingManager's sub-hash).
            host.entries.add(make_offload_key(block_hash, 0) + (0).to_bytes(4, "big"))


class _DivergentHitConnector:
    """Stands in for the TPUMultiConnector of a prefill leg that sets
    producer_divergent_hits: it reports divergent local hybrid hits, and the
    Raiden offloading child's scheduler side resolves them. It offers that
    side's host-tier estimate and poll too, as the multi-connector does, and
    counts the estimates and the resolutions."""

    supports_divergent_local_hybrid_hits = True

    def __init__(self, offload: TPURaidenOffloadingScheduler):
        self.offload = offload
        self.estimates = 0
        self.resolutions = 0

    def estimate_external_hit_tokens(self, request, num_local_tokens: int) -> int:
        self.estimates += 1
        return self.offload.estimate_external_hit_tokens(request, num_local_tokens)

    def poll_and_complete_transfers(self, idle: bool):
        # The pipeline chunk scheduler checks a prefill leg's connector for
        # this hook when it is built, and polls only in schedule(), which
        # run() does not call.
        return self.offload.poll_and_complete_transfers(idle)

    def resolve_divergent_local_hit_tokens(
        self, request, num_local: int, num_reconciled: int, block_size: int
    ) -> int | None:
        self.resolutions += 1
        return self.offload.resolve_divergent_local_hit_tokens(
            request, num_local, num_reconciled, block_size
        )


def _scheduler(
    kvm: KVCacheManager, options: dict, connector: object = None
) -> TpuPipelineChunkScheduler:
    """The scheduler's own ``__init__`` over a stub base ``__init__``, on a
    PP8 KV producer with ``kvm`` and ``connector``."""

    def base_init(self, *args, **kwargs):
        self.vllm_config = SimpleNamespace(
            additional_config={
                "tpu_pp_scheduler": options,
                "tpu_scheduler": {"promote_warmest": True},
            },
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False
            ),
            parallel_config=SimpleNamespace(pipeline_parallel_size=8),
        )
        self.need_mamba_block_aligned_split = True
        self.kv_cache_manager = kvm
        self.connector = connector
        self.running = []
        self.waiting = FCFSRequestQueue()
        self.kv_holding_waiting = FCFSRequestQueue()
        self._inflight_prefills = set()
        self.policy = SchedulingPolicy.FCFS
        self.block_size = BLOCK
        self.max_model_len = MAX_MODEL_LEN
        self.num_lookahead_tokens = 0
        self.scheduler_config = SimpleNamespace(max_num_batched_tokens=8192)

    with patch.object(Scheduler, "__init__", base_init):
        scheduler = TpuPipelineChunkScheduler()
    linear = {b: 12.0 + 0.0109 * b for b in BUCKETS}
    attn = 1.5e-7
    full = (linear[8192] + attn * 8192**2 / 2) * 1.5
    scheduler.install_cost_model(StepCostModel(BUCKETS, linear, attn, full, BLOCK))
    return scheduler


def _workload(rng: random.Random, n: int):
    """``n`` waiting requests from ``n / 2`` conversations, each extending its
    conversation's prefix by a new turn, and the prefixes to cache: about 60%
    of the conversations, in the order their requests wait (the sort
    window's first), while their blocks fit SEED_POOL_SHARE of the pool."""
    lengths = [1024, 4096, 16384, 32768, 65536, 98304, 131072 - 4096]
    conversations = []
    for c in range(max(n // 2, 1)):
        base = (c + 1) * 10_000_000
        conversations.append([base + i for i in range(rng.choice(lengths))])
    requests, cached = [], []
    budget = int(SEED_POOL_SHARE * NUM_BLOCKS)
    now = time.time()
    for i in range(n):
        prefix = conversations[i % len(conversations)]
        turn_len = rng.choice([256, 1024, 4096])
        turn = [900_000_000 + i * 10_000 + j for j in range(turn_len)]
        requests.append((f"r{i}", prefix + turn, now - rng.uniform(0, 20)))
        if i < len(conversations) and rng.random() < 0.6:
            blocks = NUM_GROUPS * -(-len(prefix) // BLOCK)
            if blocks <= budget:
                budget -= blocks
                cached.append((f"seed{i}", prefix))
    return requests, cached


def _window_hit_rate(kvm: KVCacheManager, waiting: FCFSRequestQueue) -> float:
    """The share of the sort window's requests with a prefix hit."""
    window = list(waiting)[:SORT_WINDOW]
    hits = sum(
        kvm.coordinator.find_longest_cache_hit(r.block_hashes, r.num_tokens - 1)[1] > 0
        for r in window
    )
    return hits / len(window)


def _check_window(rate: float, waiting: int, when: str) -> None:
    if rate < MIN_WINDOW_HIT_RATE:
        raise SystemExit(
            f"waiting={waiting}: {rate:.0%} of the sort window hits the cache at "
            f"the {when} of the run, under the {MIN_WINDOW_HIT_RATE:.0%} floor"
        )


def _summary(seconds: list[float]) -> dict:
    ms = sorted(1e3 * s for s in seconds)
    return {
        "p50_ms": ms[len(ms) // 2],
        "p90_ms": ms[int(len(ms) * 0.9)],
        "max_ms": ms[-1],
        "mean_ms": statistics.fmean(ms),
    }


def run(name: str, waiting: int, steps: int, examined: int = 8) -> dict:
    kvm = _manager()
    rng = random.Random(waiting)
    requests, cached = _workload(rng, waiting)
    # The sort window's prefixes are cached last, so they are the last a full
    # pool would evict.
    for request_id, token_ids in reversed(cached):
        _cache_prompt(kvm, request_id, token_ids)
    connector = host = None
    if name in DIVERGENT:
        _diverge(kvm, cached)
        host = _HostTier()
        _seed_host_tier(host, cached)
        connector = _DivergentHitConnector(_offload_scheduler(host))
    scheduler = _scheduler(kvm, CONFIGS[name], connector)
    for request_id, token_ids, arrival in requests:
        request = _request(request_id, token_ids, arrival)
        scheduler.waiting.add_request(request)
        if connector is not None:
            # vLLM's add_request registers the request with the connector.
            connector.offload.on_new_request(request)
    hit_rate_start = _window_hit_rate(kvm, scheduler.waiting)
    _check_window(hit_rate_start, waiting, "start")
    times: dict[str, list[float]] = {
        "sort": [],
        "promotion": [],
        "pending": [],
        "total": [],
        "lookup": [],
    }
    # Per step: the host-tier estimates of the sort, the promotion and the
    # pending-work estimate; the examined requests whose local hit diverged
    # and was resolved, and the host-tier store lookups their resolutions
    # made.
    estimated: list[int] = []
    resolved: list[int] = []
    store_lookups: list[int] = []
    for step in range(steps):
        # What TpuPipelineChunkScheduler.schedule() runs before vLLM's waiting
        # loop, in its order; keep the two in step.
        scheduler._step_wall_time = time.time()
        if scheduler._memo_xstep:
            scheduler._memo_trim_log()
        estimates = connector.estimates if connector else 0
        t0 = time.perf_counter()
        if scheduler._paw_sort:
            scheduler._sort_waiting_queue()
        t1 = time.perf_counter()
        if scheduler._promote_waiting:
            scheduler._select_waiting_queue_for_scheduling()
        t2 = time.perf_counter()
        scheduler._pending_step_limit()
        t3 = time.perf_counter()
        estimated.append((connector.estimates if connector else 0) - estimates)
        # The local prefix-hit lookup of the first waiting requests; in
        # divergent, with the resolver. vLLM's waiting loop reads
        # kv_holding_waiting first, which the promotion returns when it is
        # not empty; it stays empty here, so these are the requests the loop
        # looks at first.
        resolutions = connector.resolutions if connector else 0
        lookups = host.lookups if host else 0
        t4 = time.perf_counter()
        for request in list(scheduler.waiting)[:examined]:
            scheduler._get_local_prefix_cache_hit(request)
        t5 = time.perf_counter()
        scheduler._step_wall_time = None
        times["sort"].append(t1 - t0)
        times["promotion"].append(t2 - t1)
        times["pending"].append(t3 - t2)
        times["total"].append(t3 - t0)
        times["lookup"].append(t5 - t4)
        resolved.append((connector.resolutions if connector else 0) - resolutions)
        store_lookups.append((host.lookups if host else 0) - lookups)
        # The cache changes between steps: a new prefix is cached.
        length = rng.choice([2176, 8704, 21760])
        base = 700_000_000 + (step + 1) * 100_000
        _cache_prompt(kvm, f"x{step}", [base + j for j in range(length)])
    hit_rate_end = _window_hit_rate(kvm, scheduler.waiting)
    _check_window(hit_rate_end, waiting, "end")
    result = {key: _summary(value) for key, value in times.items()}
    # Only the prefix-aware admission runs the sort and the promotion and sets
    # up the sort's counters: the counts are None without it.
    prefix_aware = scheduler._prefix_aware
    result.update(
        config=name,
        waiting=waiting,
        steps=steps,
        cached_prefixes=len(cached),
        window_hit_rate_start=hit_rate_start,
        window_hit_rate_end=hit_rate_end,
        memo_hits=getattr(scheduler, "_memo_hits", 0),
        memo_computes=getattr(scheduler, "_memo_computes", 0),
        kv_producer=scheduler._is_kv_producer,
        prefix_aware=prefix_aware,
        sort_steps=scheduler._paw_sort_steps if prefix_aware else None,
        promotions=scheduler._paw_n if prefix_aware else None,
    )
    result.update(
        examined=examined,
        estimates_per_step=statistics.fmean(estimated),
        resolved_per_step=statistics.fmean(resolved),
        store_lookups_per_step=statistics.fmean(store_lookups),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--waiting", type=int, nargs="+", default=[150, 600])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--examined",
        type=int,
        default=8,
        help="waiting requests whose local prefix-hit lookup is timed per step",
    )
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args()
    init_none_hash(sha256)
    # The engine-start patches: same-step prefix hits, the prefix-cache epoch
    # and its change log.
    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    prefix_change_log.install_epoch()
    prefix_change_log.install()
    # And the chunk-aligned offload lookup the resolver's probes run under.
    vllm_torchtpu._patch_vllm_offload_fine_prefix_alignment()
    results = []
    for waiting in args.waiting:
        for name in args.configs:
            r = run(name, waiting, args.steps, args.examined)
            results.append(r)
            print(
                f"waiting={waiting:4d} {name:9s} "
                f"total p50 {r['total']['p50_ms']:7.2f} ms "
                f"p90 {r['total']['p90_ms']:7.2f} ms | "
                f"sort p50 {r['sort']['p50_ms']:6.2f} "
                f"promotion p50 {r['promotion']['p50_ms']:6.2f} "
                f"pending p50 {r['pending']['p50_ms']:6.2f} | "
                f"lookup of {r['examined']} p50 {r['lookup']['p50_ms']:7.2f} "
                f"p90 {r['lookup']['p90_ms']:7.2f} ms, "
                f"{r['estimates_per_step']:.1f} estimates, "
                f"{r['resolved_per_step']:.1f} resolved, "
                f"{r['store_lookups_per_step']:.0f} store lookups | "
                f"memo hits {r['memo_hits']} computes {r['memo_computes']} | "
                f"window hits {r['window_hit_rate_start']:.0%} / "
                f"{r['window_hit_rate_end']:.0%}",
                flush=True,
            )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
