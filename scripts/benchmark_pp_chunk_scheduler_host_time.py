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
Between steps it caches a new prefix, so the prefix-hit memo works under
cache changes. vLLM's waiting loop is not timed.

Configurations: ``main`` (no option), ``quadratic`` (``quadratic_cost``) and
``entries`` (``quadratic_cost``, ``prefix_aware`` and
``paw_aging_tok_per_s: 3000``, as the validation entries' prefill legs run).
It needs no accelerator: it runs on the host CPU, with JAX on CPU.

Usage:
  JAX_PLATFORMS=cpu python scripts/benchmark_pp_chunk_scheduler_host_time.py
  JAX_PLATFORMS=cpu python scripts/benchmark_pp_chunk_scheduler_host_time.py \
      --waiting 600 --steps 20 --json out.json
"""

from __future__ import annotations

import argparse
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
from vllm.v1.request import Request

import vllm_torchtpu
from vllm_torchtpu.core import prefix_change_log
from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.pp_chunks import StepCostModel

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
}


def _manager() -> KVCacheManager:
    mamba = MambaSpec(
        block_size=BLOCK,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    attention = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], attention),
            KVCacheGroupSpec(["m0"], mamba),
            KVCacheGroupSpec(["m1"], mamba),
            KVCacheGroupSpec(["m2"], mamba),
        ],
    )
    return KVCacheManager(
        config,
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


def _scheduler(kvm: KVCacheManager, options: dict) -> TpuPipelineChunkScheduler:
    """The scheduler's own ``__init__`` over a stub base ``__init__``, on a
    PP8 KV producer with ``kvm``."""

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
        self.connector = None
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


def run(name: str, waiting: int, steps: int) -> dict:
    kvm = _manager()
    rng = random.Random(waiting)
    requests, cached = _workload(rng, waiting)
    # The sort window's prefixes are cached last, so they are the last a full
    # pool would evict.
    for request_id, token_ids in reversed(cached):
        _cache_prompt(kvm, request_id, token_ids)
    scheduler = _scheduler(kvm, CONFIGS[name])
    for request_id, token_ids, arrival in requests:
        scheduler.waiting.add_request(_request(request_id, token_ids, arrival))
    hit_rate_start = _window_hit_rate(kvm, scheduler.waiting)
    _check_window(hit_rate_start, waiting, "start")
    times: dict[str, list[float]] = {
        "sort": [],
        "promotion": [],
        "pending": [],
        "total": [],
    }
    for step in range(steps):
        # What TpuPipelineChunkScheduler.schedule() runs before vLLM's waiting
        # loop, in its order; keep the two in step.
        scheduler._step_wall_time = time.time()
        if scheduler._memo_xstep:
            scheduler._memo_trim_log()
        t0 = time.perf_counter()
        if scheduler._paw_sort:
            scheduler._sort_waiting_queue()
        t1 = time.perf_counter()
        if scheduler._promote_waiting:
            scheduler._select_waiting_queue_for_scheduling()
        t2 = time.perf_counter()
        scheduler._pending_step_limit()
        t3 = time.perf_counter()
        scheduler._step_wall_time = None
        times["sort"].append(t1 - t0)
        times["promotion"].append(t2 - t1)
        times["pending"].append(t3 - t2)
        times["total"].append(t3 - t0)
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
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--waiting", type=int, nargs="+", default=[150, 600])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args()
    init_none_hash(sha256)
    # The engine-start patches: same-step prefix hits, the prefix-cache epoch
    # and its change log.
    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    prefix_change_log.install_epoch()
    prefix_change_log.install()
    results = []
    for waiting in args.waiting:
        for name in args.configs:
            r = run(name, waiting, args.steps)
            results.append(r)
            print(
                f"waiting={waiting:4d} {name:9s} "
                f"total p50 {r['total']['p50_ms']:7.2f} ms "
                f"p90 {r['total']['p90_ms']:7.2f} ms | "
                f"sort p50 {r['sort']['p50_ms']:6.2f} "
                f"promotion p50 {r['promotion']['p50_ms']:6.2f} "
                f"pending p50 {r['pending']['p50_ms']:6.2f} | "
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
