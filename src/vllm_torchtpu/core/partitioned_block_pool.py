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
"""Request-owned KV blocks: a block pool split into one partition per rank.

Default off. A model that keeps each request's KV on one rank of its TP group
("request DP" attention) asks for ``additional_config["kv_rank_partitions"]
= P``. The engine then sees ``P`` times the per-device block count; block
``b`` lives on rank ``b // blocks_per_rank`` at local page
``b % blocks_per_rank``, and every block of a request comes from one
partition, its owner. The owner is chosen when the request first looks up
or allocates: the partition with the fewest requests (a decode step's rows
per rank, which pad every rank's slots), then the most free blocks, below
the per-rank request cap.

Prefix affinity (``additional_config["kv_rank_prefix_affinity_slack"]``,
default -1 = off, least-loaded only; e.g. 2 turns it on): a new request goes instead to
the partition holding its longest cached prefix, among the partitions under
the cap whose request count is within ``slack`` of the fewest and whose free
blocks fit the uncached rest. Ties go to fewer requests, then more free
blocks. With no hit anywhere, the least-loaded rule decides.

Host tier (``additional_config["kv_offload_partitioned"]``, see
`offload.partitioned_manager`): one offload store per partition, at
owner-local ids (`local_id`). ``host_prefix_hit(p, request, local)`` (set
by the offload connector only with ``kv_offload_tier_assign``; None by
default) adds store ``p``'s resident prefix past the local hit to the
affinity ranking (the blocks check still counts the local hit only).

Admission is per partition: while a request allocates, the pool's free count
is its partition's, so vLLM's ``allocate_slots`` refuses a request that does
not fit its owner. Prefix-cache hits count only blocks of the request's
owner (a cached block of another partition is unusable).

A step schedules at most the per-rank request cap of requests per owner
(`take_step_tokens`). Owner choice only prefers partitions under the cap, and
requests still waiting for their KV count toward it, so every partition can
be at the cap; the per-owner step metadata and the SMEM page-table guard
(`get_tpu_min_page_size`) are sized by it and must not see more. A waiting
request whose owner is full this step is skipped for the step
(`can_schedule`, checked by the scheduler before it admits the request), so it
does not end the waiting pass for the requests behind it; a new request
prefers an owner with step slots left.

A request larger than one partition can never be admitted: every block of
a request lives on its owner, so ``allocate_slots`` refuses it forever, and
vLLM's waiting scan stops at the first refused request, so it used to stall
the whole engine (a 822k-token request at 810k tokens per partition left a
decode engine at 0 tok/s until the client timed out).
``additional_config["kv_rank_oversize_policy"]`` (`oversize_policy_from_config`)
decides what the scheduler does with such a request (`never_fits`, checked
before the request is admitted): "skip" (default) leaves it waiting but
skips it every step, so the requests behind it run; "reject" finishes it
with an error at once, which also frees the producer's KV; "wait" is the old
head-of-line stall. Requests that fit are never affected. The check is exact
only for full-attention groups (`capacity_blocks_needed`); with any other
group it is off.

``num_gpu_blocks`` need not divide by ``P``: blocks past ``P *
(num_gpu_blocks // P)`` are never handed out (the ranks hold ``num_gpu_blocks
// P`` pages each, `worker.tpu_worker._rank_share`).
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Iterable, Iterator

from vllm.logger import init_logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

logger = init_logger("vllm." + __name__)

CONFIG_KEY = "kv_rank_partitions"
AFFINITY_SLACK_KEY = "kv_rank_prefix_affinity_slack"
AFFINITY_MIN_TOKENS_KEY = "kv_rank_prefix_affinity_min_tokens"
ROUND_ROBIN_TIEBREAK_KEY = "kv_rank_round_robin_tiebreak"
BALANCE_KV_SLACK_KEY = "kv_rank_balance_kv_slack"
NO_BUCKET_BUMP_KEY = "kv_rank_no_bucket_bump"
NO_BUCKET_BUMP_OVERRIDE_KEY = "kv_rank_no_bucket_bump_override_tokens"
BALANCE_KV_REQ_WEIGHT_TOKENS = 4096
BALANCE_KV_BUCKET_PENALTY_TOKENS = 30000
DEFAULT_AFFINITY_SLACK = -1  # off unless the profile sets a slack
DEFAULT_AFFINITY_MIN_TOKENS = 0
OVERSIZE_KEY = "kv_rank_oversize_policy"
OVERSIZE_SKIP = "skip"
OVERSIZE_REJECT = "reject"
OVERSIZE_WAIT = "wait"
OVERSIZE_POLICIES = (OVERSIZE_SKIP, OVERSIZE_REJECT, OVERSIZE_WAIT)
AFFINITY_OFF = -1
# Seconds between the per-partition prefix-hit log lines (`stats_line`).
STATS_LOG_INTERVAL_S = 60.0
# `PartitionedBlockPool.count_external` sources, in log order: the owner's host
# store, another partition's store (cross-partition REMOTE read), P.
EXTERNAL_SOURCES = ("own", "remote", "P")

# Seconds between the warnings of one partition whose running requests exceed
# the step cap (`take_step_tokens`).
STARVED_LOG_INTERVAL_S = 60.0


def max_requests_per_partition(max_num_seqs: int, partitions: int) -> int:
    """The per-rank request cap: an even share of ``max_num_seqs`` plus 2 of
    slack for an uneven mix. The model's per-owner step metadata and the SMEM
    page-table bound use the same cap."""
    return max_num_seqs // partitions + 2


def partitions_from_config(vllm_config) -> int:
    extra = getattr(vllm_config, "additional_config", None) or {}
    return int(extra.get(CONFIG_KEY, 0) or 0)


def affinity_slack_from_config(vllm_config) -> int:
    """``additional_config[AFFINITY_SLACK_KEY]``: an int >= 0 (requests a
    prefix hit may sit above the least-loaded partition), or -1 / "off"
    (``AFFINITY_OFF``: least-loaded only)."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = extra.get(AFFINITY_SLACK_KEY, DEFAULT_AFFINITY_SLACK) if isinstance(
        extra, dict
    ) else DEFAULT_AFFINITY_SLACK
    if isinstance(raw, str) and raw.strip().lower() in ("off", "none", "false"):
        return AFFINITY_OFF
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = int(raw)
    except (TypeError, ValueError):
        value = None
    if value is None or value < AFFINITY_OFF or (isinstance(raw, float) and raw != value):
        raise ValueError(
            f"additional_config[{AFFINITY_SLACK_KEY!r}] must be an integer >= 0, "
            f"-1 or 'off', got {raw!r}"
        )
    return value


def affinity_min_tokens_from_config(vllm_config) -> int:
    """``additional_config[AFFINITY_MIN_TOKENS_KEY]``: minimum matched prefix
    tokens required before prefix affinity overrides least-loaded owner choice
    (0 = any positive hit; e.g. 4096 prevents a shared system prompt from
    magnetizing cold Turn-1 requests onto one partition)."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = (
        extra.get(AFFINITY_MIN_TOKENS_KEY, DEFAULT_AFFINITY_MIN_TOKENS)
        if isinstance(extra, dict)
        else DEFAULT_AFFINITY_MIN_TOKENS
    )
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = int(raw)
    except (TypeError, ValueError):
        value = None
    if value is None or value < 0 or (isinstance(raw, float) and raw != value):
        raise ValueError(
            f"additional_config[{AFFINITY_MIN_TOKENS_KEY!r}] must be an "
            f"integer >= 0, got {raw!r}"
        )
    return value


def round_robin_tiebreak_from_config(vllm_config) -> bool:
    """``additional_config[ROUND_ROBIN_TIEBREAK_KEY]``: when True, normalize
    partition 0's null block via used-block count and break ties round-robin
    across all P partitions so sequential / cold requests populate every
    partition's HBM cache evenly instead of piling onto partition 1."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = extra.get(ROUND_ROBIN_TIEBREAK_KEY, False) if isinstance(extra, dict) else False
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
    raise ValueError(
        f"additional_config[{ROUND_ROBIN_TIEBREAK_KEY!r}] must be a bool, got {raw!r}"
    )


def balance_kv_slack_from_config(vllm_config) -> int:
    """``additional_config[BALANCE_KV_SLACK_KEY]`` (or env
    ``VLLM_TPU_KV_RANK_BALANCE_KV_SLACK``): when > 0, `_least_loaded` balances
    per-partition active KV context work (`active_tokens[i] + 4096 * reqs[i]`)
    across DP=8 partitions within `requests[i] <= min_requests + slack` using a
    minimax `(max_work + 30000 * max_reqs)` cost so long AgentX prompts do not
    pile onto one rank and stall all other ranks at `tp_row_ag_rh_pair`."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = extra.get(BALANCE_KV_SLACK_KEY) if isinstance(extra, dict) else None
    if raw is None:
        env_raw = os.environ.get("VLLM_TPU_KV_RANK_BALANCE_KV_SLACK", "").strip()
        if not env_raw:
            return 0
        raw = env_raw
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"additional_config[{BALANCE_KV_SLACK_KEY!r}] must be an int >= 0, "
            f"got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"additional_config[{BALANCE_KV_SLACK_KEY!r}] must be >= 0, got {val}"
        )
    return val


def no_bucket_bump_from_config(vllm_config) -> bool:
    """``additional_config[NO_BUCKET_BUMP_KEY]`` (or env
    ``VLLM_TPU_KV_RANK_NO_BUCKET_BUMP``): when True, neither prefix affinity
    (`_choose`) nor KV-work balancing (`_least_loaded`) may pick a partition
    that increases ``max(self.requests)`` whenever an eligible partition with
    strictly fewer requests than the current maximum can hold the request.
    Prevents 24x cache-magnetism skew and 43% decode token-bucket padding waste
    while preserving full prefix affinity across all non-bumping partitions."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = extra.get(NO_BUCKET_BUMP_KEY) if isinstance(extra, dict) else None
    if raw is None:
        env_raw = os.environ.get("VLLM_TPU_KV_RANK_NO_BUCKET_BUMP", "").strip()
        if not env_raw:
            return False
        raw = env_raw
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
    raise ValueError(
        f"additional_config[{NO_BUCKET_BUMP_KEY!r}] must be a bool, got {raw!r}"
    )


def no_bucket_bump_override_tokens_from_config(vllm_config) -> int:
    """``additional_config[NO_BUCKET_BUMP_OVERRIDE_KEY]`` (or env
    ``VLLM_TPU_KV_RANK_NO_BUCKET_BUMP_OVERRIDE_TOKENS``): when > 0 and
    ``no_bucket_bump`` is enabled, a partition that would bump
    ``max(self.requests)`` (still within ``lo + affinity_slack``) is allowed
    to override ``no_bucket_bump`` if its cached prefix exceeds the best
    non-bumping partition's prefix by at least this many tokens. Prevents
    throwing away 16k-200k token multi-turn HBM/DRAM prefix hits just to
    avoid a 1-request bucket step while still keeping zero/small-hit Turn-0
    requests flat across all partitions."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = extra.get(NO_BUCKET_BUMP_OVERRIDE_KEY) if isinstance(extra, dict) else None
    if raw is None:
        env_raw = os.environ.get(
            "VLLM_TPU_KV_RANK_NO_BUCKET_BUMP_OVERRIDE_TOKENS", ""
        ).strip()
        if not env_raw:
            return 0
        raw = env_raw
    if isinstance(raw, bool):
        raise ValueError(
            f"additional_config[{NO_BUCKET_BUMP_OVERRIDE_KEY!r}] must be an int, "
            f"got {raw!r}"
        )
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"additional_config[{NO_BUCKET_BUMP_OVERRIDE_KEY!r}] must be an int, "
            f"got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"additional_config[{NO_BUCKET_BUMP_OVERRIDE_KEY!r}] must be >= 0, "
            f"got {val}"
        )
    return val


def oversize_policy_from_config(vllm_config) -> str:
    """``additional_config[OVERSIZE_KEY]``: what the scheduler does with a
    request that no partition can ever hold (`PartitionedBlockPool.never_fits`):
    "wait" (default: the request stays queued, the old behavior), "skip" or
    "reject" (`OVERSIZE_POLICIES`)."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    raw = extra.get(OVERSIZE_KEY, OVERSIZE_WAIT) if isinstance(extra, dict) else None
    value = str(raw if raw is not None else OVERSIZE_WAIT).strip().lower()
    if value not in OVERSIZE_POLICIES:
        raise ValueError(
            f"additional_config[{OVERSIZE_KEY!r}] must be one of "
            f"{OVERSIZE_POLICIES}, got {raw!r}"
        )
    return value


class _PartitionedQueue:
    """The pool's ``free_block_queue``: one queue per partition; pops and the
    free count follow the pool's current partition, frees go home."""

    def __init__(self, pool: PartitionedBlockPool, queues: list[FreeKVCacheBlockQueue]):
        self._pool = pool
        self.queues = queues

    def _home(self, block: KVCacheBlock) -> FreeKVCacheBlockQueue:
        return self.queues[self._pool.partition_of(block.block_id)]

    def _current(self) -> FreeKVCacheBlockQueue:
        p = self._pool.current
        if p is None:
            raise RuntimeError("partitioned block pool: allocation outside a request")
        return self.queues[p]

    @property
    def num_free_blocks(self) -> int:
        p = self._pool.current
        if p is None:
            return sum(q.num_free_blocks for q in self.queues)
        return self.queues[p].num_free_blocks

    def popleft(self) -> KVCacheBlock:
        return self._current().popleft()

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        return self._current().popleft_n(n)

    def remove(self, block: KVCacheBlock) -> None:
        self._home(block).remove(block)

    def append(self, block: KVCacheBlock) -> None:
        self._home(block).append(block)

    def _by_home(self, blocks: Iterable[KVCacheBlock]) -> dict[int, list[KVCacheBlock]]:
        out: dict[int, list[KVCacheBlock]] = {}
        for b in blocks:
            out.setdefault(self._pool.partition_of(b.block_id), []).append(b)
        return out

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        for p, bs in self._by_home(blocks).items():
            self.queues[p].prepend_n(bs)

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        for p, bs in self._by_home(blocks).items():
            self.queues[p].append_n(bs)

    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        return [b for q in self.queues for b in q.get_all_free_blocks()]


class PartitionedBlockPool(BlockPool):
    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        *args,
        partitions: int,
        max_requests_per_partition: int = 0,
        affinity_slack: int = AFFINITY_OFF,
        affinity_min_tokens: int = DEFAULT_AFFINITY_MIN_TOKENS,
        round_robin_tiebreak: bool = False,
        balance_kv_slack: int = 0,
        no_bucket_bump: bool = False,
        no_bucket_bump_override_tokens: int = 0,
        **kwargs,
    ):
        super().__init__(num_gpu_blocks, enable_caching, hash_block_size, *args, **kwargs)
        self.partitions = partitions
        self.blocks_per_partition = num_gpu_blocks // partitions
        self.max_requests_per_partition = max_requests_per_partition
        n = self.blocks_per_partition
        # Block 0 is the null block (partition 0, popped by the base class).
        queues = [
            FreeKVCacheBlockQueue(
                [b for b in self.blocks[p * n : (p + 1) * n] if not b.is_null]
            )
            for p in range(partitions)
        ]
        self.free_block_queue = _PartitionedQueue(self, queues)  # type: ignore[assignment]
        # Usable blocks of the largest partition (partition 0 also holds the
        # null block): the most one request can ever get (`never_fits`).
        self._partition_cap = [q.num_free_blocks for q in queues]
        self.max_partition_blocks = max(self._partition_cap, default=0)
        # When True (enabled automatically under kv_offload_cross_partition),
        # `_least_loaded` normalizes partition 0's null block via used-block
        # count and breaks ties round-robin across all P partitions so every
        # partition's host DRAM store fills evenly instead of hammering one
        # lowest-index partition.
        self.round_robin_tiebreak = bool(round_robin_tiebreak)
        self.balance_kv_slack = max(0, int(balance_kv_slack))
        self.no_bucket_bump = bool(no_bucket_bump)
        self.no_bucket_bump_override_tokens = max(
            0, int(no_bucket_bump_override_tokens)
        )
        self._rr_cursor = 0
        self.current: int | None = None
        self.owner: dict[str, int] = {}
        self.requests = [0] * partitions
        self.active_tokens = [0] * partitions
        self._owner_tokens: dict[str, int] = {}
        # Rows a step may give one partition (`take_step_tokens`; 0 = no cap)
        # and the rows a decode request takes (1 + speculative tokens).
        self.step_token_cap = 0
        self.decode_rows = 1
        # Hard cap of one partition's step tokens from the largest compiled
        # token bucket (`set_bucket_token_cap`; 0 = none).
        self.bucket_token_cap = 0
        self._step_tokens = [0] * partitions
        # Rows of decode-sized requests each partition took this step.
        self._step_decode_tokens = [0] * partitions
        # Requests each partition scheduled this step and their rows
        # (`take_step_tokens`).
        self._step_requests: list[dict[str, int]] = [{} for _ in range(partitions)]
        # Running requests the step cap turned away, per partition, since its
        # last warning, and the time of that warning.
        self._starved = [0] * partitions
        self._starved_logged_at: dict[int, float] = {}
        # Prefix affinity (`assign`). ``prefix_hit(request)`` is the request's
        # cached prefix in tokens on the current partition and
        # ``blocks_needed(tokens)`` the blocks ``tokens`` new tokens take;
        # `install` sets both from the KV cache manager.
        self.affinity_slack = affinity_slack
        self.affinity_min_tokens = max(0, int(affinity_min_tokens))
        self.prefix_hit: Callable[[object], int] | None = None
        self.blocks_needed: Callable[[int], int] | None = None
        # Tier-aware assign (A2, off unless the offload connector sets it):
        # tokens past ``local`` resident in partition ``p``'s host store.
        self.host_prefix_hit: Callable[[int, object, int], int] | None = None
        # Optional batched counterpart: given [(partition, local_hit), ...] and
        # request, returns {partition: host_prefix_tokens} in one parallel round
        # trip across out-of-process partition store servers.
        self.host_prefix_hits_batch: (
            Callable[[list[tuple[int, int]], object], dict[int, int]] | None
        ) = None
        # Exact blocks ``tokens`` tokens take over all KV cache groups, set by
        # `install` only when every group is plain full attention (a sliding
        # window or other group needs fewer; None = `never_fits` is off).
        self.capacity_blocks_needed: Callable[[int], int] | None = None
        # Per-partition watermark set by `install` (mirrors kv_cache_manager.watermark_blocks).
        self.watermark_blocks: int = 0
        # Last partition bound/scoped for a request during this step; used by
        # PrefixAwareScheduler._inflight_prefill_reserved_blocks to scope
        # async-load reservations to the admitting request's partition.
        self._last_scoped_partition: int | None = None
        # Partition-local drain reservations for large waiting requests that
        # cannot fit any partition yet: `req_id -> partition` and inverse
        # `partition -> req_id`. Reserving one partition lets it drain without
        # starvation while the remaining partitions keep decoding unimpeded.
        self._drain_targets: dict[str, int] = {}
        self._drain_reserved: dict[int, str] = {}
        # Optional callback returning per-partition reserved blocks for in-flight
        # async loads/prefills (installed by PrefixAwareScheduler).
        self.partition_reserved_blocks: Callable[[int], int] | None = None
        # Optional callback returning how many requests on partition `i` are
        # currently WAITING_FOR_REMOTE_KVS (not yet Running). Used by
        # `can_admit_or_reserve_drain` to prefer draining partitions whose
        # occupied blocks belong to actively Running decode requests.
        self.partition_inflight_kv_fetches: Callable[[int], int] | None = None
        self._affinity_broken = False
        # Per partition, at owner binding: requests, their prompt tokens and
        # the cached prefix tokens on the owner; ``moves`` = bindings the
        # affinity sent away from the least-loaded partition.
        self.queries = [0] * partitions
        self.query_tokens = [0] * partitions
        self.hit_tokens = [0] * partitions
        self.moves = 0
        # Per partition, the prompt tokens served from outside the owner's
        # HBM, by source (`count_external`): the owner's host store, another
        # partition's store (cross-partition REMOTE) and P. Empty until the
        # first one is counted; the line then splits each partition's hits.
        self.external_tokens: dict[str, list[int]] = {}
        self._stats_logged_at = time.monotonic()
        self._stats_logged_queries = 0

    def set_step_token_cap(self, max_num_batched_tokens: int, decode_rows: int) -> None:
        """Cap each partition's rows per step at ``max_num_batched_tokens //
        P``: the runner pads a step to ``P * max(rows per owner)``
        (`sequence_layout._rank_owned_tokens`), which then stays within the
        step budget (and so within the compiled token buckets). A prefill
        chunk on one owner would otherwise pad to ``P`` times its rows."""
        self.step_token_cap = max(0, int(max_num_batched_tokens)) // self.partitions
        self.decode_rows = max(1, int(decode_rows))

    def set_bucket_token_cap(self, max_compile_bucket: int) -> None:
        """Cap each partition's step tokens at ``max_compile_bucket // P``
        for decodes too: the runner pads a step to ``P * max(rows per
        owner)``, which must fit the largest compiled token bucket or the
        step raises ("exceeds runner max compile bucket"). A decode request
        counts ``decode_rows`` (1 + speculative tokens), so at bucket 512,
        P 8, 8 rows per decode an owner takes at most 8 decodes a step; a
        9th is deferred to a later step. Balanced batches below the cap are
        unchanged."""
        self.bucket_token_cap = max(0, int(max_compile_bucket)) // self.partitions

    def begin_step(self) -> None:
        self._step_tokens = [0] * self.partitions
        self._step_decode_tokens = [0] * self.partitions
        self._step_requests = [{} for _ in range(self.partitions)]

    def end_step(self) -> None:
        """Forget the step's slots: owner choice between steps ignores them."""
        self.begin_step()

    def _effective_request_cap(self) -> int:
        """Per-partition concurrent/step request cap: the tighter of
        ``max_requests_per_partition`` and ``bucket_token_cap // decode_rows``
        so owner selection and ``can_schedule`` never admit a request that
        ``take_step_tokens`` would silently defer at 0 rows every step."""
        cap = self.max_requests_per_partition
        if self.bucket_token_cap > 0 and self.decode_rows > 0:
            bcap = self.bucket_token_cap // self.decode_rows
            if bcap > 0:
                cap = min(cap, bcap) if cap > 0 else bcap
        return cap

    def _step_full(self, i: int) -> bool:
        slots = self._effective_request_cap()
        return 0 < slots <= len(self._step_requests[i])

    def never_fits(self, request, reserve_blocks: int = 0) -> bool:
        """Whether ``request``'s ``num_tokens`` (plus ``reserve_blocks``, the
        spec decode step the scheduler keeps free for an async load) need more
        blocks than the largest partition has: no owner can ever admit it.
        Counted one token short (a load may leave the last prompt token to
        compute), so a request at the boundary is never called oversized.
        False when the block count is not known exactly."""
        need = self.capacity_blocks_needed
        if need is None:
            return False
        tokens = max(int(getattr(request, "num_tokens", 0) or 0) - 1, 0)
        return need(tokens) + max(0, int(reserve_blocks)) > self.max_partition_blocks

    def max_tokens_per_request(self) -> int | None:
        """Most tokens one request can hold (one partition), None if unknown."""
        need = self.capacity_blocks_needed
        if need is None:
            return None
        lo, hi = 0, 1
        while need(hi) <= self.max_partition_blocks:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if need(mid) <= self.max_partition_blocks:
                lo = mid
            else:
                hi = mid
        return lo

    def can_schedule(self, request) -> bool:
        """Whether ``request``'s owner (the one it has or would get now;
        registers nothing) has a step slot for it."""
        p = self.owner.get(request.request_id)
        if p is None:
            # Unassigned: `_choose` and `_least_loaded` both pick a non-full
            # partition whenever any exists, so checking step slots directly
            # avoids redundant HBM + remote StoreServer prefix probes on every
            # waiting-queue pass.
            return any(not self._step_full(i) for i in range(self.partitions))
        return not self._step_full(p) or request.request_id in self._step_requests[p]

    def take_step_tokens(
        self, request_id: str, num_new_tokens: int, request=None
    ) -> int:
        """The rows of ``num_new_tokens`` the request's owner can still take
        this step (`set_step_token_cap`). Decode-sized requests always get
        theirs (a reserve of one decode step per request slot is kept out of
        the prefill share); prefill chunks are cut to what is left, possibly
        0 (the scheduler then skips the request this step). An owner that
        already scheduled ``max_requests_per_partition`` other requests this
        step gives 0 rows: the cap bounds a step's requests per owner. Under
        ``bucket_token_cap`` an owner's step never passes the largest
        compiled token bucket: a decode that would is deferred, a prefill
        chunk is cut."""
        if num_new_tokens <= 0:
            return num_new_tokens
        slots = self.max_requests_per_partition
        cap = self.step_token_cap
        hard = self.bucket_token_cap
        if cap <= 0 and slots <= 0 and hard <= 0:
            return num_new_tokens
        p = self.assign(request_id, request)
        step_requests = self._step_requests[p]
        if self._step_full(p) and request_id not in step_requests:
            if _is_running(request):
                self._warn_starved(p)
            return 0
        used = self._step_tokens[p]
        if hard > 0:
            if num_new_tokens <= self.decode_rows:
                # A decode pads to decode_rows on its owner: all or nothing.
                if used + self.decode_rows > hard:
                    if _is_running(request):
                        self._warn_starved(p)
                    return 0
                self._step_decode_tokens[p] += self.decode_rows
                self._step_tokens[p] = used + self.decode_rows
                step_requests[request_id] = (
                    step_requests.get(request_id, 0) + num_new_tokens
                )
                return num_new_tokens
            num_new_tokens = max(0, min(num_new_tokens, hard - used))
        if cap > 0:
            if num_new_tokens > self.decode_rows:
                reserve = min((slots or 1) * self.decode_rows, cap // 2)
                # Decode rows already taken this step come out of the
                # reserve, not on top of it (``used`` holds them too): with
                # the reserve full of scheduled decodes a waiting request
                # would otherwise get 0 rows every step until its owner's
                # decodes finish.
                reserve = max(0, reserve - self._step_decode_tokens[p])
                num_new_tokens = max(0, min(num_new_tokens, cap - reserve - used))
            else:
                self._step_decode_tokens[p] += num_new_tokens
            self._step_tokens[p] = used + num_new_tokens
        elif hard > 0:
            self._step_tokens[p] = used + num_new_tokens
        if num_new_tokens > 0:
            step_requests[request_id] = step_requests.get(request_id, 0) + num_new_tokens
        return num_new_tokens

    def _warn_starved(self, p: int, now: float | None = None) -> bool:
        """A running request of partition ``p`` got no rows: ``p`` runs more
        requests than the step cap (owner choice only prefers partitions under
        it). Its later requests wait until earlier ones finish. Warn once per
        partition per ``STARVED_LOG_INTERVAL_S``."""
        self._starved[p] += 1
        now = time.monotonic() if now is None else now
        last = self._starved_logged_at.get(p)
        if last is not None and now - last < STARVED_LOG_INTERVAL_S:
            return False
        self._starved_logged_at[p] = now
        logger.warning(
            "kv_rank_partitions: partition %d holds %d requests, more than the "
            "%d a step schedules per partition; %d running request-steps got no "
            "rows since the last warning (they wait until earlier requests finish).",
            p,
            self.requests[p],
            self.max_requests_per_partition,
            self._starved[p],
        )
        self._starved[p] = 0
        return True

    def partition_of(self, block_id: int) -> int:
        return min(block_id // self.blocks_per_partition, self.partitions - 1)

    def local_id(self, block_id: int) -> tuple[int, int]:
        """(owner rank, page on that rank) of engine block ``block_id``."""
        p = block_id // self.blocks_per_partition
        if not 0 <= p < self.partitions:
            raise ValueError(
                f"block {block_id} is past the last partition "
                f"({self.partitions} x {self.blocks_per_partition})"
            )
        return p, block_id - p * self.blocks_per_partition

    def engine_id(self, partition: int, local: int) -> int:
        """Engine block id of page ``local`` on rank ``partition``."""
        return partition * self.blocks_per_partition + local

    def owner_of(self, request_id: str) -> int | None:
        """The request's owner partition, None before one is assigned."""
        return self.owner.get(request_id)

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        """A hit only on the current owner's blocks (any block outside a
        request)."""
        if self.current is None:
            return super().get_cached_block(block_hash, kv_cache_group_ids)
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        out = []
        for gid in kv_cache_group_ids:
            blocks = self.cached_block_hash_to_block._cache.get(
                make_block_hash_with_group_id(block_hash, gid)
            )
            if blocks is None:
                return None
            cands = blocks.values() if isinstance(blocks, dict) else (blocks,)
            mine = next(
                (b for b in cands if self.partition_of(b.block_id) == self.current), None
            )
            if mine is None:
                return None
            out.append(mine)
        return out

    def _full(self, i: int) -> bool:
        cap = self._effective_request_cap()
        return bool(cap) and self.requests[i] >= cap

    def _partition_reserve(self, i: int, reserve_blocks: int = 0) -> int:
        extra = int(reserve_blocks)
        if self.partition_reserved_blocks is not None:
            extra += max(0, int(self.partition_reserved_blocks(i)))
        return max(0, extra)

    def _needed_on_partition(
        self,
        i: int,
        request,
        hit_tokens: int = 0,
        reserve_blocks: int = 0,
    ) -> int:
        if request is None or self.blocks_needed is None:
            return 0
        raw_tokens = max(0, int(getattr(request, "num_tokens", 0) or 0) - int(hit_tokens))
        base = int(self.blocks_needed(raw_tokens))
        # Apply per-partition watermark only when partition `i` has active
        # requests (an empty partition has nothing to protect from preemption
        # and must admit boundary-sized requests that passed `never_fits`).
        wm = self.watermark_blocks if self.requests[i] > 0 else 0
        return base + wm + self._partition_reserve(i, reserve_blocks)

    def _is_drain_blocked(self, i: int, req_id: str | None) -> bool:
        holder = self._drain_reserved.get(i)
        return holder is not None and holder != req_id

    def prune_drain_reservations(self, active_waiting_ids: set[str]) -> None:
        """Drop drain reservations for requests no longer waiting."""
        if not self._drain_targets:
            return
        for req_id in list(self._drain_targets):
            if req_id not in active_waiting_ids or req_id in self.owner:
                p = self._drain_targets.pop(req_id, None)
                if p is not None and self._drain_reserved.get(p) == req_id:
                    self._drain_reserved.pop(p, None)

    def release_drain_reservation(self, req_id: str) -> None:
        p = self._drain_targets.pop(req_id, None)
        if p is not None and self._drain_reserved.get(p) == req_id:
            self._drain_reserved.pop(p, None)

    def can_admit_or_reserve_drain(
        self,
        request,
        *,
        reserve_blocks: int = 0,
        max_drain_partitions: int | None = None,
    ) -> bool:
        """Whether ``request`` (unallocated) can fit on at least one eligible
        partition right now.

        If NO eligible partition has enough free blocks right now, reserves one
        drain partition (the non-reserved partition with the most free blocks,
        up to ``max_drain_partitions`` total concurrently draining partitions)
        so that partition drains exclusively for ``request`` without starvation
        while the remaining partitions keep admitting requests behind it.
        """
        if request is None or self.blocks_needed is None:
            return True
        req_id = getattr(request, "request_id", None)
        if req_id is None:
            return True
        # Already bound to a partition (e.g., pending lookup or landed KV):
        # do not interfere here.
        if req_id in self.owner:
            return True
        # Completely idle engine: let allocate_slots make the final call.
        if not any(self.requests):
            self.release_drain_reservation(req_id)
            return True
        queues = self.free_block_queue.queues
        eligible = [
            i
            for i in range(self.partitions)
            if not self._full(i)
            and not self._step_full(i)
            and not self._is_drain_blocked(i, req_id)
        ]
        if not eligible:
            return False
        # Fast path: fits without needing any prefix-cache hit.
        for i in eligible:
            if queues[i].num_free_blocks >= self._needed_on_partition(
                i, request, 0, reserve_blocks
            ):
                self.release_drain_reservation(req_id)
                return True
        # Prefix-hit path: check if an eligible partition's local HBM prefix hit
        # reduces new blocks enough to fit.
        if self.prefix_hit is not None:
            for i in eligible:
                hit = self.hit_on(i, request)
                if hit > 0 and queues[i].num_free_blocks >= self._needed_on_partition(
                    i, request, hit, reserve_blocks
                ):
                    self.release_drain_reservation(req_id)
                    return True
        # No eligible partition fits right now: reserve one drain partition for
        # this request (sticky across steps until it fits or leaves waiting).
        if req_id not in self._drain_targets:
            cap = (
                max_drain_partitions
                if max_drain_partitions is not None
                else max(1, min(2, self.partitions // 4))
            )
            if len(self._drain_reserved) < cap:
                candidates = [
                    i for i in range(self.partitions) if i not in self._drain_reserved
                ]
                if candidates:
                    # Pick a partition guaranteed to drain: strongly prefer
                    # partitions with 0 pending KV-fetch requests (100% Running
                    # decode requests), then most free blocks and fewest reqs.
                    def _drain_rank(i: int) -> tuple[int, int, int, int]:
                        kv_fetches = (
                            int(self.partition_inflight_kv_fetches(i))
                            if self.partition_inflight_kv_fetches is not None
                            else 0
                        )
                        return (
                            1 if kv_fetches == 0 else 0,
                            queues[i].num_free_blocks,
                            -self.requests[i],
                            -i,
                        )

                    p_drain = max(candidates, key=_drain_rank)
                    self._drain_targets[req_id] = p_drain
                    self._drain_reserved[p_drain] = req_id
        return False

    def _inflight_fetches(self) -> list[int] | None:
        fn = self.partition_inflight_kv_fetches
        if fn is None:
            return None
        return [max(0, int(fn(i))) for i in range(self.partitions)]

    def _least_loaded(
        self, request=None, *, reserve_blocks: int = 0
    ) -> int:
        queues = self.free_block_queue.queues
        req_id = getattr(request, "request_id", None) if request is not None else None
        fetches = self._inflight_fetches()
        n = self.partitions
        if self.balance_kv_slack > 0:
            cursor = self._rr_cursor
            cap = self._partition_cap
            req_toks = (
                max(0, int(getattr(request, "num_tokens", 0) or 0))
                if request is not None
                else 0
            )
            step_full = [self._step_full(i) for i in range(n)]
            full = [self._full(i) for i in range(n)]
            drain_blk = [self._is_drain_blocked(i, req_id) for i in range(n)]
            cant_fit = [
                (
                    (need := self._needed_on_partition(i, request, 0, reserve_blocks)) > 0
                    and queues[i].num_free_blocks < need
                )
                for i in range(n)
            ]
            eligible = [
                i
                for i in range(n)
                if not step_full[i] and not full[i] and not drain_blk[i] and not cant_fit[i]
            ]
            lo_req = min(
                (self.requests[i] for i in eligible),
                default=min(self.requests, default=0),
            )
            works = [
                self.active_tokens[i] + BALANCE_KV_REQ_WEIGHT_TOKENS * self.requests[i]
                for i in range(n)
            ]
            add_work = req_toks + BALANCE_KV_REQ_WEIGHT_TOKENS
            slack = self.balance_kv_slack

            def work_key(i: int):
                over_slack = self.requests[i] > lo_req + slack
                new_max_work = max(
                    works[j] + (add_work if j == i else 0) for j in range(n)
                )
                new_max_req = max(
                    self.requests[j] + (1 if j == i else 0) for j in range(n)
                )
                used = cap[i] - queues[i].num_free_blocks
                if self.no_bucket_bump:
                    return (
                        step_full[i],
                        full[i],
                        drain_blk[i],
                        cant_fit[i],
                        over_slack,
                        new_max_req,
                        new_max_work,
                        works[i],
                        self.requests[i],
                        fetches[i] if fetches is not None else 0,
                        used,
                        (i - cursor) % n if self.round_robin_tiebreak else i,
                    )
                score = new_max_work + BALANCE_KV_BUCKET_PENALTY_TOKENS * new_max_req
                return (
                    step_full[i],
                    full[i],
                    drain_blk[i],
                    cant_fit[i],
                    over_slack,
                    score,
                    works[i],
                    self.requests[i],
                    fetches[i] if fetches is not None else 0,
                    used,
                    (i - cursor) % n if self.round_robin_tiebreak else i,
                )

            return min(range(n), key=work_key)
        if self.round_robin_tiebreak:
            cursor = self._rr_cursor
            cap = self._partition_cap

            def key(i: int):
                need = self._needed_on_partition(i, request, 0, reserve_blocks)
                cant_fit = need > 0 and queues[i].num_free_blocks < need
                return (
                    self._step_full(i),
                    self._full(i),
                    self._is_drain_blocked(i, req_id),
                    cant_fit,
                    self.requests[i],
                    fetches[i] if fetches is not None else 0,
                    cap[i] - queues[i].num_free_blocks,
                    (i - cursor) % n,
                )

            return min(range(n), key=key)

        def key(i: int):
            need = self._needed_on_partition(i, request, 0, reserve_blocks)
            cant_fit = need > 0 and queues[i].num_free_blocks < need
            return (
                self._step_full(i),
                self._full(i),
                self._is_drain_blocked(i, req_id),
                cant_fit,
                self.requests[i],
                fetches[i] if fetches is not None else 0,
                -queues[i].num_free_blocks,
                i,
            )

        return min(range(self.partitions), key=key)

    @contextlib.contextmanager
    def _scope(self, partition: int | None) -> Iterator[None]:
        prev = self.current
        self.current = partition
        try:
            yield
        finally:
            self.current = prev

    def hit_on(self, partition: int, request) -> int:
        """``request``'s cached prefix (tokens) on ``partition``."""
        if self.prefix_hit is None:
            return 0
        with self._scope(partition):
            return int(self.prefix_hit(request))

    def _choose(self, request, *, reserve_blocks: int = 0) -> tuple[int, int | None, int]:
        """``(owner, hit on owner or None if not looked up, least-loaded)``
        for a new request; registers nothing."""
        base = self._least_loaded(request, reserve_blocks=reserve_blocks)
        if request is None or self.prefix_hit is None or self.affinity_slack < 0:
            return base, None, base
        req_id = getattr(request, "request_id", None)
        fetches = self._inflight_fetches()
        try:
            lo = min(self.requests)
            hi = max(self.requests)
            queues = self.free_block_queue.queues
            override_toks = self.no_bucket_bump_override_tokens
            strict_no_bump = self.no_bucket_bump and lo < hi and override_toks <= 0
            best, best_key, base_hit = base, None, None
            best_bump, best_bump_key, best_bump_hit = base, None, None
            best_non_bump_rank_hit = 0
            eligible: list[tuple[int, int, int, bool]] = []
            for i in range(self.partitions):
                would_bump = self.no_bucket_bump and lo < hi and self.requests[i] >= hi
                if (
                    self._full(i)
                    or self._step_full(i)
                    or self._is_drain_blocked(i, req_id)
                    or self.requests[i] > lo + self.affinity_slack
                    or (strict_no_bump and would_bump)
                ):
                    continue
                hit = self.hit_on(i, request)
                if i == base:
                    base_hit = hit
                free = queues[i].num_free_blocks
                if free < self._needed_on_partition(i, request, hit, reserve_blocks):
                    continue
                eligible.append((i, hit, free, would_bump))
            host_hits: dict[int, int] | None = None
            if eligible and self.host_prefix_hits_batch is not None:
                host_hits = self.host_prefix_hits_batch(
                    [(i, hit) for i, hit, _, _ in eligible], request
                )
            for i, hit, free, would_bump in eligible:
                rank_hit = hit
                if host_hits is not None:
                    rank_hit += max(0, int(host_hits.get(i, 0)))
                elif self.host_prefix_hit is not None:
                    rank_hit += max(0, int(self.host_prefix_hit(i, request, hit)))
                if not would_bump and rank_hit > best_non_bump_rank_hit:
                    best_non_bump_rank_hit = rank_hit
                if rank_hit <= 0 or rank_hit < self.affinity_min_tokens:
                    continue
                nf = fetches[i] if fetches is not None else 0
                if self.round_robin_tiebreak:
                    used = self._partition_cap[i] - free
                    key = (
                        rank_hit,
                        -self.requests[i],
                        -nf,
                        -used,
                        -((i - self._rr_cursor) % self.partitions),
                    )
                else:
                    key = (rank_hit, -self.requests[i], -nf, free, -i)
                if would_bump:
                    if best_bump_key is None or key > best_bump_key:
                        best_bump, best_bump_key, best_bump_hit = i, key, hit
                else:
                    if best_key is None or key > best_key:
                        best, best_key, best_hit = i, key, hit
            if (
                best_bump_key is not None
                and best_bump_key[0] >= best_non_bump_rank_hit + override_toks
            ):
                return best_bump, best_bump_hit, base
            if best_key is not None:
                return best, best_hit, base
            return base, base_hit, base
        except Exception:
            if not self._affinity_broken:
                self._affinity_broken = True
                logger.exception(
                    "kv_rank_partitions: prefix-affinity lookup failed; "
                    "least-loaded owners from now on."
                )
            self.affinity_slack = AFFINITY_OFF
            return base, None, base

    def preview(self, request) -> int:
        """The owner ``request`` has or would get now (registers nothing)."""
        p = self.owner.get(request.request_id)
        return p if p is not None else self._choose(request)[0]

    def owner_hit(self, request, lookup: Callable[[], int]) -> int:
        """``lookup()`` (a prefix-cache lookup for ``request``) scoped to the
        owner ``request`` has or would get now: the hit it can use, not a hit
        on any partition."""
        p = self.owner.get(request.request_id)
        if p is None:
            p, hit, _ = self._choose(request)
            if hit is not None:
                return hit
        with self._scope(p):
            return int(lookup())

    def assign(self, request_id: str, request=None) -> int:
        """The request's owner partition (chosen on first call): its longest
        cached prefix within the affinity slack, else the least-loaded."""
        p = self.owner.get(request_id)
        if p is not None:
            return p
        p, hit, base = self._choose(request)
        self.owner[request_id] = p
        self.requests[p] += 1
        toks = (
            max(0, int(getattr(request, "num_tokens", 0) or 0))
            if request is not None
            else 0
        )
        self._owner_tokens[request_id] = toks
        self.active_tokens[p] += toks
        self.release_drain_reservation(request_id)
        self._rr_cursor = (p + 1) % self.partitions
        if request is not None and self.prefix_hit is not None:
            self._count(p, hit, base, request)
        return p

    def _count(self, p: int, hit: int | None, base: int, request) -> None:
        if hit is None:
            try:
                hit = self.hit_on(p, request)
            except Exception:
                hit = 0
        self.queries[p] += 1
        self.query_tokens[p] += int(request.num_tokens)
        self.hit_tokens[p] += hit
        self.moves += p != base
        self.maybe_log_stats()

    def count_external(self, request_id: str, source: str, tokens: int) -> None:
        """Count ``tokens`` of ``request_id``'s prompt loaded from ``source``
        (one of `EXTERNAL_SOURCES`) on its owner; ignored without an owner."""
        if tokens <= 0 or source not in EXTERNAL_SOURCES:
            return
        p = self.owner.get(request_id)
        if p is None:
            return
        if not self.external_tokens:
            self.external_tokens = {s: [0] * self.partitions for s in EXTERNAL_SOURCES}
        self.external_tokens[source][p] += int(tokens)

    def stats_line(self) -> str:
        """``kv_rank_partitions prefix hits: p0 hit/query (rate) ... total
        hit/query (rate); assign slack=S queries=N moves=M requests=[..]``,
        tokens since start. Once external hits are counted it ends with
        ``; hbm/own/remote/P: p0 a/b/c/d ... total a/b/c/d (rates)``: the HBM
        hit at binding, then the tokens loaded from the owner's store, from
        another partition's store and from P."""

        def rate(h: int, q: int) -> str:
            return f"{h}/{q} ({h / q:.2f})" if q else f"{h}/{q} (-)"

        parts = " ".join(
            f"p{i} {rate(self.hit_tokens[i], self.query_tokens[i])}"
            for i in range(self.partitions)
        )
        slack = "off" if self.affinity_slack < 0 else self.affinity_slack
        return (
            f"kv_rank_partitions prefix hits: {parts} total "
            f"{rate(sum(self.hit_tokens), sum(self.query_tokens))}; assign "
            f"slack={slack} queries={sum(self.queries)} moves={self.moves} "
            f"requests={self.requests}"
            + self._sources_line()
        )

    def _sources_line(self) -> str:
        ext = self.external_tokens
        if not ext:
            return ""
        cols = [self.hit_tokens] + [ext[s] for s in EXTERNAL_SOURCES]
        parts = " ".join(
            f"p{i} " + "/".join(str(c[i]) for c in cols) for i in range(self.partitions)
        )
        totals = [sum(c) for c in cols]
        q = sum(self.query_tokens)
        rates = "/".join(f"{t / q:.2f}" for t in totals) if q else "-"
        return (
            f"; hbm/own/remote/P: {parts} total "
            f"{'/'.join(str(t) for t in totals)} ({rates})"
        )

    def maybe_log_stats(self, now: float | None = None) -> bool:
        """Log `stats_line` at INFO every ``STATS_LOG_INTERVAL_S`` with new
        queries."""
        now = time.monotonic() if now is None else now
        total = sum(self.queries)
        if total == self._stats_logged_queries:
            return False
        if now - self._stats_logged_at < STATS_LOG_INTERVAL_S:
            return False
        self._stats_logged_at = now
        self._stats_logged_queries = total
        logger.info("%s", self.stats_line())
        return True

    def release(self, request_id: str) -> None:
        """Unbind a freed request (finished, aborted or preempted). A request
        preempted after it was scheduled this step leaves the step: its slot
        and rows go back to the owner."""
        self.release_drain_reservation(request_id)
        p = self.owner.pop(request_id, None)
        toks = self._owner_tokens.pop(request_id, 0)
        if p is not None:
            self.requests[p] -= 1
            self.active_tokens[p] = max(0, self.active_tokens[p] - toks)
            rows = self._step_requests[p].pop(request_id, None)
            if rows is not None and self.step_token_cap > 0:
                self._step_tokens[p] = max(0, self._step_tokens[p] - rows)
                if rows <= self.decode_rows:
                    self._step_decode_tokens[p] = max(
                        0, self._step_decode_tokens[p] - rows
                    )

    @contextlib.contextmanager
    def for_request(self, request_id: str, request=None) -> Iterator[int]:
        prev = self.current
        self.current = self.assign(request_id, request)
        self._last_scoped_partition = self.current
        try:
            yield self.current
        finally:
            self.current = prev


def _is_running(request) -> bool:
    from vllm.v1.request import RequestStatus

    return getattr(request, "status", None) == RequestStatus.RUNNING


def pool_of(manager) -> PartitionedBlockPool | None:
    """``manager``'s partitioned block pool, or None."""
    return _pool_of(manager)


def _pool_of(manager) -> PartitionedBlockPool | None:
    pool = getattr(manager, "block_pool", None)
    return pool if isinstance(pool, PartitionedBlockPool) else None


def install(
    kv_cache_manager,
    partitions: int,
    max_requests_per_partition: int = 0,
    affinity_slack: int = AFFINITY_OFF,
    affinity_min_tokens: int = DEFAULT_AFFINITY_MIN_TOKENS,
    round_robin_tiebreak: bool = False,
    balance_kv_slack: int = 0,
    no_bucket_bump: bool = False,
    no_bucket_bump_override_tokens: int = 0,
) -> None:
    """Swap ``kv_cache_manager``'s block pool for a partitioned one (before
    any allocation) and route its per-request calls through the owner."""
    old = kv_cache_manager.block_pool
    pool = PartitionedBlockPool(
        old.num_gpu_blocks,
        old.enable_caching,
        old.hash_block_size,
        enable_kv_cache_events=old.enable_kv_cache_events,
        metrics_collector=old.metrics_collector,
        partitions=partitions,
        max_requests_per_partition=max_requests_per_partition,
        affinity_slack=affinity_slack,
        affinity_min_tokens=affinity_min_tokens,
        round_robin_tiebreak=round_robin_tiebreak,
        balance_kv_slack=balance_kv_slack,
        no_bucket_bump=no_bucket_bump,
        no_bucket_bump_override_tokens=no_bucket_bump_override_tokens,
    )
    kv_cache_manager.block_pool = pool
    coordinator = getattr(kv_cache_manager, "coordinator", None)
    if coordinator is not None:
        coordinator.block_pool = pool
        for m in getattr(coordinator, "single_type_managers", ()):
            m.block_pool = pool
            m._null_block = pool.null_block
        _attach_prefix_lookup(pool, kv_cache_manager, coordinator)
    logger.info(
        "kv_rank_partitions=%d: request cap %d, prefix-affinity owner slack %s, "
        "balance_kv_slack=%d, no_bucket_bump=%s, no_bucket_bump_override_tokens=%d",
        partitions,
        max_requests_per_partition,
        "off" if affinity_slack < 0 else affinity_slack,
        balance_kv_slack,
        no_bucket_bump,
        no_bucket_bump_override_tokens,
    )
    # KVCacheManager.watermark_blocks was sized against the whole P-rank pool,
    # while allocate_slots sees only one partition's free blocks inside
    # pool.for_request(). Scale watermark_blocks per partition so e.g.
    # --watermark 0.05 reserves 5% per partition instead of 5%*P (40% at P=8).
    old_wm = getattr(kv_cache_manager, "watermark_blocks", 0)
    if partitions > 1 and isinstance(old_wm, int) and old_wm > 0:
        per_part_wm = max(1, old_wm // partitions)
        kv_cache_manager._unpartitioned_watermark_blocks = old_wm
        kv_cache_manager.watermark_blocks = per_part_wm
        pool.watermark_blocks = per_part_wm
        logger.info(
            "kv_rank_partitions=%d: scaled watermark_blocks %d -> %d per partition",
            partitions,
            old_wm,
            per_part_wm,
        )
    allocate, free = kv_cache_manager.allocate_slots, kv_cache_manager.free
    lookups = {
        name: getattr(kv_cache_manager, name)
        for name in ("get_computed_blocks", "get_computed_blocks_for_connector")
        if hasattr(kv_cache_manager, name)
    }

    def _has_allocated_blocks(request_id: str) -> bool:
        coord = getattr(kv_cache_manager, "coordinator", None)
        if coord is None:
            return False
        for m in getattr(coord, "single_type_managers", ()):
            req_to_blocks = getattr(m, "req_to_blocks", None)
            if req_to_blocks is not None and req_to_blocks.get(request_id):
                return True
        return False

    def _scoped(fn):
        def call(request, *args, **kwargs):
            with pool.for_request(request.request_id, request):
                return fn(request, *args, **kwargs)

        return call

    for name, fn in lookups.items():
        setattr(kv_cache_manager, name, _scoped(fn))

    def allocate_slots(request, *args, **kwargs):
        had_blocks = _has_allocated_blocks(request.request_id)
        with pool.for_request(request.request_id, request) as p:
            # If partition `p` has no other active requests (only this fresh
            # admission, requests[p] <= 1), do not enforce watermark headroom
            # for running requests living on OTHER partitions.
            if (
                not had_blocks
                and pool.requests[p] <= 1
                and kwargs.get("has_scheduled_reqs") is True
            ):
                kwargs = dict(kwargs)
                kwargs["has_scheduled_reqs"] = False
            result = allocate(request, *args, **kwargs)
        if result is None and not had_blocks:
            # Failed fresh admission must release its owner binding so the
            # request never stays permanently pinned to a busy partition or
            # leaks `requests[p] += 1` while waiting.
            pool.release(request.request_id)
        return result

    def free_request(request, *args, **kwargs):
        try:
            return free(request, *args, **kwargs)
        finally:
            pool.release(request.request_id)

    kv_cache_manager.allocate_slots = allocate_slots
    kv_cache_manager.free = free_request
    # Async scheduling with defer_block_free frees finished requests through
    # `pop_blocks_for_free(request)` instead of `free(request)`. Without
    # wrapping it, `pool.owner` and `pool.requests[p]` leak +1 on every
    # deferred free, starving partitions and wedging `_full(p)` permanently.
    pop_for_free = getattr(kv_cache_manager, "pop_blocks_for_free", None)
    if pop_for_free is not None:

        def pop_blocks_for_free(request, *args, **kwargs):
            try:
                return pop_for_free(request, *args, **kwargs)
            finally:
                pool.release(request.request_id)

        kv_cache_manager.pop_blocks_for_free = pop_blocks_for_free


def _attach_prefix_lookup(pool: PartitionedBlockPool, kv_cache_manager, coordinator) -> None:
    """``pool.prefix_hit``: the coordinator's longest cache hit (the lookup
    vLLM's ``get_computed_blocks`` does, scoped by ``pool.current``), and
    ``pool.blocks_needed``: blocks over all KV cache groups."""

    def prefix_hit(request) -> int:
        if not getattr(kv_cache_manager, "enable_caching", False):
            return 0
        if getattr(request, "skip_reading_prefix_cache", False):
            return 0
        hashes = getattr(request, "block_hashes", None)
        if not hashes:
            return 0
        result = coordinator.find_longest_cache_hit(hashes, max(request.num_tokens - 1, 0))
        return int(result[1])

    pool.prefix_hit = prefix_hit
    config = getattr(coordinator, "kv_cache_config", None)
    sizes = [
        int(g.kv_cache_spec.block_size)
        for g in getattr(config, "kv_cache_groups", None) or ()
    ]
    if sizes:
        pool.blocks_needed = lambda tokens: sum(-(-tokens // b) for b in sizes)
        specs = [g.kv_cache_spec for g in config.kv_cache_groups]
        if all(_exact_full_attention(s) for s in specs):
            pool.capacity_blocks_needed = pool.blocks_needed


def _exact_full_attention(spec) -> bool:
    """Whether a request's blocks in this group are exactly ``ceil(tokens /
    block_size)``: plain full attention / MLA (also inside a uniform-type
    group), no sliding window or chunked local attention."""
    try:
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            MLAAttentionSpec,
            UniformTypeKVCacheSpecs,
        )
    except ImportError:  # pragma: no cover - older vLLM
        return False
    if isinstance(spec, UniformTypeKVCacheSpecs):
        inner = list(spec.kv_cache_specs.values())
        return bool(inner) and all(_exact_full_attention(s) for s in inner)
    return (
        type(spec) in (FullAttentionSpec, MLAAttentionSpec)
        and getattr(spec, "sliding_window", None) is None
        and getattr(spec, "attention_chunk_size", None) is None
    )
