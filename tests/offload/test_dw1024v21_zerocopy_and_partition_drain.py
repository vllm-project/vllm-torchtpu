"""Unit tests for dw1024v21:

1. Zero-copy split TargetLanding staging (`StagingLayout.row_split > 1` with
   `staging_blocks` not divisible by `row_split`, e.g. 7549 blocks / split 14 =
   539 rows + 3 tail blocks) — bit-exact round-trip pack/unpack without slicing
   the underlying landing storage.
2. `PartitionedBlockPool` failed fresh admission releases owner binding &
   `requests[p]` (never permanently pins a waiting request to a busy partition).
3. `PartitionedBlockPool._least_loaded` & `_choose` prefer a partition with
   enough free blocks over a partition with fewer requests that cannot fit.
4. `PartitionedBlockPool.can_admit_or_reserve_drain` + `PrefixAwareScheduler`
   partition-local drain + non-blocking `paw_remote_fifo` bypass:
   - Giant waiting request reserves ONE drain partition (emptiest) and returns
     False from `_handle_blocked_waiting_request` so requests behind it keep
     admitting into the other partitions instead of stalling all 8 partitions.
   - Reserved drain partition is protected from smaller requests -> zero
     starvation for the giant request.
   - Once drain partition empties (even with other partitions running), empty
     partition skips cross-partition watermark so boundary requests admit.
   - Per-partition `_inflight_prefill_reserved_blocks()` scopes async-load
     reservations to the admitting request's partition instead of subtracting
     the 8-partition global sum.
   - Negative control: when giant request CAN fit, strict `paw_remote_fifo`
     still holds younger requests behind it.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core import partitioned_block_pool as pbp
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.offload.partitioned_manager import PartitionedRaidenManager
from vllm_torchtpu.offload.raiden_staging import (
    PoolGeometry,
    StagingBuffer,
    StagingLayout,
    make_pack_fn,
    make_unpack_fn,
)


# ---------------------------------------------------------------------------
# 1. Zero-copy split TargetLanding pack/unpack tests
# ---------------------------------------------------------------------------


def test_zero_copy_split_staging_bit_exact_roundtrip_non_divisible_blocks():
    """Simulates MiniMax-M3 TargetLanding where num_blocks is NOT divisible by
    row_split (e.g. 7549 % 14 = 3 -> 539 rows of 14 blocks + 3 tail blocks).
    Verifies bit-exact round-trip pack/unpack on raw (staging_blocks, ..., 128)
    tensor with zero slice view."""
    num_blocks = 31  # 31 // 4 = 7 rows, 3 tail blocks unused
    row_split = 4
    rows = num_blocks // row_split
    # Two pools whose total page bytes = 4 * 512 = 2048 B -> divisible by 4 * 128 = 512.
    p0_np = np.arange(num_blocks * 16 * 64, dtype=np.int16).reshape(num_blocks, 16, 64)
    p1_np = (np.arange(num_blocks * 8 * 128, dtype=np.int8) ^ 0x5A).reshape(
        num_blocks, 8, 128
    )
    # p0 page = 16*64*2 = 2048 B, p1 page = 8*128*1 = 1024 B -> payload = 3072 B
    # padded_row_bytes(3072) = 4096 B -> 4096 / (4 * 128) = 8 tiles per split block.
    layout = StagingLayout(
        num_blocks=num_blocks,
        rows=rows,
        pools=(
            PoolGeometry(shape=p0_np.shape, dtype="int16", itemsize=2),
            PoolGeometry(shape=p1_np.shape, dtype="int8", itemsize=1),
        ),
        dma=False,
        row_split=row_split,
        staging_blocks=num_blocks,
    )
    assert layout.row_bytes == 4096
    assert layout.staging_shape == (num_blocks, (4096 // row_split) // 128, 128)

    pack_fn = make_pack_fn(layout)
    unpack_fn = make_unpack_fn(layout)

    staging = jnp.zeros(layout.staging_shape, dtype=jnp.int8)
    src_pools = [jnp.asarray(p0_np), jnp.asarray(p1_np)]
    dst_pools = [jnp.zeros_like(src_pools[0]), jnp.zeros_like(src_pools[1])]

    src_blocks = jnp.asarray([2, 17, 30], dtype=jnp.int32)
    stg_rows = jnp.asarray([0, 3, 6], dtype=jnp.int32)  # last valid row = 6 (blocks 24..27)
    dst_blocks = jnp.asarray([5, 11, 29], dtype=jnp.int32)

    packed = pack_fn(staging, src_pools, src_blocks, stg_rows)
    # Tail blocks (28, 29, 30) must remain untouched zeros.
    assert np.all(np.asarray(packed[rows * row_split :]) == 0)

    unpacked = unpack_fn(dst_pools, packed, stg_rows, dst_blocks)
    for sb, db in zip([2, 17, 30], [5, 11, 29]):
        np.testing.assert_array_equal(np.asarray(unpacked[0][db]), p0_np[sb])
        np.testing.assert_array_equal(np.asarray(unpacked[1][db]), p1_np[sb])


def test_staging_buffer_accepts_raw_unviewed_landing_tensor():
    """StagingBuffer with row_split + staging_blocks accepts raw landing buffer
    directly (`staging.tensor is landing`), avoiding any slice/view copy."""
    num_blocks = 31
    row_split = 4
    rows = num_blocks // row_split
    lives = [
        torch.zeros((num_blocks, 16, 64), dtype=torch.int16),
        torch.zeros((num_blocks, 8, 128), dtype=torch.int8),
    ]
    block_bytes = 4096 // row_split
    landing = torch.zeros(
        (num_blocks, block_bytes // 128, 128), dtype=torch.int8
    )
    buf = StagingBuffer(
        lives,
        num_blocks=num_blocks,
        rows=rows,
        device=landing.device,
        dma=False,
        tensor=landing,
        row_split=row_split,
        staging_blocks=num_blocks,
    )
    assert buf.tensor is landing
    assert buf.layout.row_split == row_split
    assert buf.layout.staging_blocks == num_blocks


# ---------------------------------------------------------------------------
# Helpers for PartitionedBlockPool & PrefixAwareScheduler tests
# ---------------------------------------------------------------------------


def _req(req_id: str, num_tokens: int, arrival: float = 1.0, *, remote: bool = True):
    r = SimpleNamespace(
        request_id=req_id,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        num_computed_tokens=0,
        arrival_time=arrival,
        status=RequestStatus.WAITING,
        skip_reading_prefix_cache=False,
        block_hashes=[],
        num_preemptions=0,
        kv_transfer_params={"uuid": 100, "num_tokens": num_tokens} if remote else None,
    )
    return r


def _make_pool(
    partitions: int = 8,
    blocks_per_partition: int = 100,
    watermark_blocks: int = 5,
    max_reqs_per_part: int = 10,
    block_size: int = 128,
):
    pool = pbp.PartitionedBlockPool(
        num_gpu_blocks=partitions * blocks_per_partition,
        enable_caching=True,
        hash_block_size=block_size,
        partitions=partitions,
        max_requests_per_partition=max_reqs_per_part,
        affinity_slack=4,
    )
    pool.watermark_blocks = watermark_blocks
    pool.blocks_needed = lambda toks: -(-toks // block_size) if toks > 0 else 0
    pool.capacity_blocks_needed = pool.blocks_needed
    pool.prefix_hit = lambda _req: 0
    return pool


def _consume_blocks(pool: pbp.PartitionedBlockPool, partition: int, n: int) -> list[KVCacheBlock]:
    with pool._scope(partition):
        return pool.free_block_queue.popleft_n(n)


# ---------------------------------------------------------------------------
# 2. Failed fresh allocate_slots releases owner binding & requests[p]
# ---------------------------------------------------------------------------


def test_failed_fresh_allocate_slots_releases_owner_and_does_not_pin():
    """Regression: previously, get_computed_blocks() called pool.assign() and
    pinned pool.owner[req]=p + requests[p]+=1; when allocate_slots returned
    None, the owner stayed leaked forever on full partition p."""
    alloc_blocks: dict[str, list[int]] = {}

    class FakeMgr:
        req_to_blocks = alloc_blocks

    class FakeCoord:
        single_type_managers = [FakeMgr()]

        def find_longest_cache_hit(self, hashes, max_len):
            return ((), 0, 0)

    class FakeKVM:
        enable_caching = True
        watermark_blocks = 40  # 40 // 8 = 5 per partition
        coordinator = FakeCoord()

        def __init__(self):
            self.block_pool = pbp.BlockPool(8 * 100, True, 128)
            self.fail_next = False
            self.saw_has_scheduled = []

        def get_computed_blocks(self, request):
            return ((), 0)

        def allocate_slots(self, request, *args, **kwargs):
            self.saw_has_scheduled.append(kwargs.get("has_scheduled_reqs"))
            if self.fail_next:
                return None
            alloc_blocks[request.request_id] = [1]
            return [1]

        def free(self, request):
            alloc_blocks.pop(request.request_id, None)

    kvm = FakeKVM()
    pbp.install(kvm, partitions=8, max_requests_per_partition=10)
    pool = kvm.block_pool

    r_wait = _req("r_wait", 50 * 128)
    kvm.get_computed_blocks(r_wait)
    assert r_wait.request_id in pool.owner
    p_first = pool.owner[r_wait.request_id]
    assert pool.requests[p_first] == 1

    # Fresh admission fails -> owner & requests[p] MUST be released!
    kvm.fail_next = True
    assert kvm.allocate_slots(r_wait, 1, has_scheduled_reqs=True) is None
    assert r_wait.request_id not in pool.owner
    assert pool.requests[p_first] == 0
    # Empty partition (requests[p] <= 1) should have cleared cross-partition watermark.
    assert kvm.saw_has_scheduled[-1] is False

    # Running request (already holds blocks) failing to grow MUST keep its owner!
    kvm.fail_next = False
    r_run = _req("r_run", 10 * 128)
    assert kvm.allocate_slots(r_run, 1, has_scheduled_reqs=True) is not None
    p_run = pool.owner[r_run.request_id]
    kvm.fail_next = True
    assert kvm.allocate_slots(r_run, 1, has_scheduled_reqs=True) is None
    assert pool.owner[r_run.request_id] == p_run
    assert pool.requests[p_run] == 1


# ---------------------------------------------------------------------------
# 3. _least_loaded prefers partition that FITS over fewer-requests full partition
# ---------------------------------------------------------------------------


def test_least_loaded_prefers_fitting_partition_over_fewer_requests_full_partition():
    """p0 has 1 giant request (only 15 free blocks), while p1..p7 have 2 small
    requests (80 free blocks). A 50-block request MUST go to p1..p7, not p0."""
    pool = _make_pool(partitions=8, blocks_per_partition=100, watermark_blocks=5)
    # p0: 1 giant req using 84 blocks -> 15 free (partition 0 has 99 usable due to null block)
    pool.owner["giant0"] = 0
    pool.requests[0] = 1
    _consume_blocks(pool, 0, 84)
    # p1..p7: 2 small reqs each using 20 blocks -> 80 free
    for p in range(1, 8):
        pool.owner[f"s{p}_a"] = p
        pool.owner[f"s{p}_b"] = p
        pool.requests[p] = 2
        _consume_blocks(pool, p, 20)

    r_med = _req("r_med", 50 * 128)  # needs 50 + 5 wm = 55 blocks
    chosen, _, _ = pool._choose(r_med)
    assert chosen != 0
    assert pool.free_block_queue.queues[chosen].num_free_blocks >= 55


# ---------------------------------------------------------------------------
# 4. Partition-local drain + non-blocking paw_remote_fifo bypass + zero starvation
# ---------------------------------------------------------------------------


def test_partition_local_drain_does_not_stall_other_partitions_and_never_starves():
    """All 8 partitions hold ~45% KV (55 free blocks each). A giant 80-block
    request arrives at FIFO head:
    1) Reserves ONE drain partition (p_drain = most free blocks) and returns False
       from can_admit_or_reserve_drain().
    2) Smaller requests behind it keep getting assigned ONLY to p != p_drain
       (never starving p_drain!).
    3) Once p_drain finishes its running requests and hits 100 free blocks,
       the giant request immediately admits on p_drain and releases its lock."""
    pool = _make_pool(partitions=8, blocks_per_partition=100, watermark_blocks=5)
    held: dict[int, list[KVCacheBlock]] = {}
    # Make p3 slightly emptier (60 free vs 50 free on others) -> p3 should be chosen as p_drain.
    for p in range(8):
        used = 40 if p == 3 else 50
        pool.owner[f"init_{p}"] = p
        pool.requests[p] = 1
        held[p] = _consume_blocks(pool, p, used)

    r_giant = _req("r_giant", 80 * 128, arrival=1.0)
    assert pool.can_admit_or_reserve_drain(r_giant, reserve_blocks=1) is False
    assert pool._drain_targets.get("r_giant") == 3
    assert pool._drain_reserved.get(3) == "r_giant"

    # 6 smaller requests behind r_giant must ALL admit on partitions != 3!
    for idx in range(6):
        r_small = _req(f"small_{idx}", 10 * 128, arrival=2.0 + idx)
        assert pool.can_admit_or_reserve_drain(r_small, reserve_blocks=1) is True
        p_assigned = pool.assign(r_small.request_id, r_small)
        assert p_assigned != 3, "smaller request stole reserved drain partition 3!"

    # Now finish init_3 on partition 3 -> p3 drains to 100 free blocks, 0 requests!
    pool.free_block_queue.append_n(held[3])
    pool.release("init_3")
    assert pool.requests[3] == 0

    # Giant request now immediately fits p3 and releases its drain reservation!
    assert pool.can_admit_or_reserve_drain(r_giant, reserve_blocks=1) is True
    assert "r_giant" not in pool._drain_targets
    assert 3 not in pool._drain_reserved
    assert pool.assign(r_giant.request_id, r_giant) == 3


def test_paw_remote_fifo_bypasses_draining_giant_and_keeps_strict_fifo_when_fitting():
    """Positive + Negative control for paw_remote_fifo with PartitionedBlockPool:
    - Positive: when oldest remote req cannot fit any partition, it reserves a
      drain partition and is bypassed for this step so younger remote reqs can
      admit onto the other 7 partitions.
    - Negative: when oldest remote req CAN fit, strict FIFO still holds younger
      remote reqs behind it if oldest stays WAITING."""
    pool = _make_pool(partitions=8, blocks_per_partition=100, watermark_blocks=5)
    for p in range(8):
        pool.owner[f"init_{p}"] = p
        pool.requests[p] = 1
        _consume_blocks(pool, p, 50)

    r_giant = _req("giant", 80 * 128, arrival=1.0)
    r_young = _req("young", 10 * 128, arrival=2.0)

    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s.kv_cache_manager = SimpleNamespace(block_pool=pool, enable_caching=True)
    s.waiting = deque([r_giant, r_young])
    s.kv_holding_waiting = deque()
    s.skipped_waiting = deque()
    s.running = []
    s._fifo_on = True
    s._fifo_order = []
    s._fifo_head = 0
    s._fifo_step_skipped = set()
    s._kv_oversize_policy = pbp.OVERSIZE_SKIP
    s._kv_oversize_seen = set()
    s._kv_oversize_count = 0
    s._sib_hold = False
    s._sib_max_s = 0.0
    s._long_cap = 0
    s._paw_max_inflight_loads = 0
    s._spec_decode_step_blocks = lambda: 1
    s._inflight_prefills = set()
    s._request_remaining_blocks = lambda r: 2
    pool.partition_reserved_blocks = s._partition_inflight_reserved_blocks

    # Patch base _handle_blocked_waiting_request directly on MRO base (works across vLLM versions).
    base_cls = PrefixAwareScheduler.__mro__[2]
    with patch.object(base_cls, "_handle_blocked_waiting_request", create=True, return_value=True):
        # Positive case: giant doesn't fit -> skipped, young IS allowed on other partitions!
        s._fifo_begin_step()
        assert s._handle_blocked_waiting_request(r_giant) is False
        assert "giant" in s._fifo_step_skipped
        assert s._handle_blocked_waiting_request(r_young) is True

        # Negative control: small oldest req DOES fit -> strict FIFO blocks younger req!
        r_old_fit = _req("old_fit", 10 * 128, arrival=0.5)
        s.waiting = deque([r_old_fit, r_young])
        s._fifo_begin_step()
        assert s._handle_blocked_waiting_request(r_old_fit) is True
        # old_fit stayed WAITING (not skipped for drain) -> young MUST wait!
        assert s._handle_blocked_waiting_request(r_young) is False


def test_per_partition_inflight_prefill_reserved_blocks():
    """Verify _inflight_prefill_reserved_blocks() only sums in-flight prefills
    on the admitting request's partition, not across all 8 partitions."""
    pool = _make_pool(partitions=8, blocks_per_partition=100, watermark_blocks=5)
    inflight = []
    for p in range(8):
        for k in range(4):
            r = _req(f"inf_{p}_{k}", 10 * 128)
            pool.owner[r.request_id] = p
            pool.requests[p] += 1
            inflight.append(r)

    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s.kv_cache_manager = SimpleNamespace(block_pool=pool)
    s._inflight_prefills = inflight
    # 10 remaining blocks per inflight req -> 320 globally, only 40 on partition 2!
    s._request_remaining_blocks = lambda r: 10

    pool._last_scoped_partition = 2
    assert s._inflight_prefill_reserved_blocks() == 40
    assert s._partition_inflight_reserved_blocks(2) == 40


def test_partitioned_manager_peek_owner_ignores_stale_after_release():
    """After pool.release(req_id), peek_owner() must query preview() instead of
    returning a stale _req_owner cached from a failed earlier attempt."""
    pool = _make_pool(partitions=4, blocks_per_partition=50, watermark_blocks=2)
    mgrs = [SimpleNamespace() for _ in range(4)]
    pm = PartitionedRaidenManager(mgrs, blocks_per_partition=50)
    pm.bind_pool(pool)

    r = _req("req_x", 5 * 128)
    p0 = pool.assign(r.request_id, r)
    assert pm.owner(r.request_id) == p0  # caches _req_owner["req_x"] = p0
    pool.release(r.request_id)
    # Fill p0 so preview picks another partition.
    pool.requests[p0] = 10
    assert pm.peek_owner(r) != p0


def test_target_landing_prefix_hit_unpacks_all_suffix_pages():
    """Regression test for stage3_target_packed (d1) GSM8K -1.67pp accuracy bug:
    when Decode has a local prefix hit (skip_tokens > 0), TPURaidenConnectorScheduler
    already sliced local_block_ids to suffix-only pages and dst_skip_bytes clips
    the prefix at the producer. TargetLanding.finish() MUST unpack ALL suffix rows
    (never double-skipping prefix_pages).
    - Positive (GSM8K 5-shot case): prefix_pages=5, suffix_pages=2 -> unpacks all 2.
    - Positive (AgentX partial chunk): prefix_pages=10, suffix_pages=118 -> unpacks all 118.
    - Negative control: unpack=None (failed/non-owner part) calls no unpack and retires rows."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed

    landing = owned_packed.TargetLanding(rows=256)

    # 1. GSM8K 5-shot case: prefix_pages > len(suffix_pages) — old bug unpacked 0 pages!
    gsm_pages = [101, 102]
    gsm_rows = landing.take(
        "req1.own-t",
        gsm_pages,
        draft_part="req1.own-d",
        owner=True,
        prefix_pages=5,
    )
    assert len(gsm_rows) == 2
    seen: list[tuple[list[int], list[int]]] = []
    fences: list[str] = []
    assert landing.finish(
        "req1.own-t",
        lambda rows, pages: seen.append((list(rows), list(pages))),
        fence=lambda: (fences.append("f1") or "f1"),
    ) is True
    assert seen == [(gsm_rows, gsm_pages)]
    assert fences == ["f1"]

    # 2. AgentX boundary chunk case: prefix_pages < len(suffix_pages) — old bug dropped 10 pages!
    agentx_pages = list(range(1000, 1118))
    agentx_rows = landing.take(
        "req2#0.own-t",
        agentx_pages,
        draft_part="req2#0.own-d",
        owner=True,
        prefix_pages=10,
    )
    assert len(agentx_rows) == 118
    seen.clear()
    assert landing.finish(
        "req2#0.own-t",
        lambda rows, pages: seen.append((list(rows), list(pages))),
        fence=lambda: "f2",
    ) is True
    assert seen == [(agentx_rows, agentx_pages)]

    # 3. Negative control: unpack=None does not invoke unpack or create a fence, still retires rows.
    neg_rows = landing.take(
        "req3.own-t",
        [201, 202, 203],
        draft_part="req3.own-d",
        owner=False,
        prefix_pages=4,
    )
    assert landing.retire_for_draft("req3.own-d") is True
    assert "req3.own-t" in landing.retired
    assert landing.retired["req3.own-t"] == neg_rows
    assert "req3.own-t" not in landing.fences


# =============================================================================
# 4. dw1024v23 Deadlock-Freedom Guards (j-c29503a9 root causes)
# =============================================================================


def test_preprobe_blocks_unregistered_unchunked_from_starving_target_landing():
    """Guard 1 (reproduces j-c29503a9 deadlock at 01:17:02Z):
    10 unregistered unchunked loads (parent='') arrive ahead of a registered
    128-page chunk while TargetLanding has 640 rows.
    - Positive (pre-dispatch probe): unregistered unchunked loads hold 0
      TargetLanding rows, while the registered 128-page chunk dispatches
      immediately!
    - Negative control: once an unchunked load IS probed REGISTERED, it
      dispatches immediately too."""
    from concurrent.futures import Future
    import threading
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed

    w = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    w.tp_rank = 0
    w._stage3_submit_lock = threading.Lock()
    w._stage3_parked_status_probe = True
    w._stage3_target_landing = owned_packed.TargetLanding(rows=640)
    w._stage3_draft_landing = None
    w._stage3_draft_landing_free = []
    w._stage3_owned_chunk_window = 8
    w._stage3_chunk_inflight = {}
    w._stage3_pending_submits = {}
    w._stage3_reattempts = set()
    w._stage3_pull_park_exempt = True
    w._stage3_pull_park_free = True
    w._stage3_finished_loads_pending_cleanup = set()
    w._stage3_chunk_rank = {}
    w._stage3_unreachable_sources = {}
    w._stage3_queued_probe_jobs = {}
    w._stage3_queued_probe_last = {}
    w._stage3_queued_ready_keys = set()
    w._stage3_queued_seen_at = {}
    w._stage3_queued_probe_stats = tc.Counter()
    w._stage3_chunked = {
        "parent_reg": SimpleNamespace(pending={"parent_reg.c0"}, failed=False, aborted=False),
    }

    registered_set: set[tuple[str, int]] = set()

    class _FakeFacade:
        def get_request_block_status(self, keys):
            return [
                tc._STAGE3_REGISTRY_STATUS_REGISTERED
                if k in registered_set
                else tc._STAGE3_REGISTRY_STATUS_UNKNOWN
                for k in keys
            ]

    w._stage3_source_facades = {"10.0.0.1:27000": _FakeFacade()}

    def _inline_submit(fn):
        f = Future()
        f.set_result(fn())
        return f

    w._stage3_parked_probe_submit = _inline_submit

    # Build 8 unregistered unchunked loads (8 * 100 = 800 rows > 640!)
    # followed by 1 registered 128-page chunk.
    queue = []
    for i in range(8):
        meta = SimpleNamespace(
            source_req_id=f"unchunk_{i}",
            uuid=100 + i,
            local_block_ids=list(range(100)),
            src_controller_address="10.0.0.1:27000",
        )
        queue.append(
            tc._Stage3QueuedChunk(
                chunk_id=f"dst_unchunk_{i}",
                parent="",
                req_meta=meta,
                dst_controller_address="10.0.0.2:28000",
                tp_group=None,
            )
        )
    reg_meta = SimpleNamespace(
        source_req_id="reg_req.c0",
        uuid=999,
        local_block_ids=list(range(128)),
        src_controller_address="10.0.0.1:27000",
    )
    for k in w._stage3_owned_part_keys(reg_meta):
        registered_set.add(k)
    queue.append(
        tc._Stage3QueuedChunk(
            chunk_id="parent_reg.c0",
            parent="parent_reg",
            req_meta=reg_meta,
            dst_controller_address="10.0.0.2:28000",
            tp_group=None,
        )
    )
    w._stage3_owned_chunk_queue = queue

    # Step 1: probe + plan -> ONLY the registered chunk dispatches; unregistered
    # unchunked loads hold 0 TargetLanding rows!
    w._probe_stage3_queued_owned_registrations(now=1000.0)
    dispatch, drop = w._plan_stage3_owned_chunks(now=1000.0)
    assert drop == []
    assert dispatch == ["parent_reg.c0"]
    assert w._stage3_target_landing.num_free() == 640  # nothing consumed yet

    # Negative control: once unchunk_0 registers on Prefill, next probe dispatches it.
    for k in w._stage3_owned_part_keys(queue[0].req_meta):
        registered_set.add(k)
    w._probe_stage3_queued_owned_registrations(now=1001.0)
    dispatch2, _ = w._plan_stage3_owned_chunks(now=1001.0)
    assert "dst_unchunk_0" in dispatch2
    assert "dst_unchunk_1" not in dispatch2

    # Wait-budget expiry fallback: after wait_budget_s, unregistered items dispatch to fail cleanly.
    dispatch3, _ = w._plan_stage3_owned_chunks(now=2000.0)
    assert "dst_unchunk_1" in dispatch3


def test_bypassed_younger_reqs_reserve_inflight_headroom_for_draining_oldest():
    """Guard 2: when an older giant request is draining a partition, younger
    bypassed requests must leave >= 4..8 slots free in VLLM_TPU_KV_MAX_INFLIGHT_LOADS
    so older Prefill lockstep-group holders can never be locked out at 32/32."""
    pool = _make_pool(partitions=8, blocks_per_partition=100, watermark_blocks=5)
    for p in range(8):
        pool.owner[f"init_{p}"] = p
        pool.requests[p] = 1
        _consume_blocks(pool, p, 50)

    r_giant = _req("giant", 80 * 128, arrival=1.0)
    r_young = _req("young", 10 * 128, arrival=2.0)

    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s.kv_cache_manager = SimpleNamespace(block_pool=pool, enable_caching=True)
    s.waiting = deque([r_giant, r_young])
    s.kv_holding_waiting = deque()
    s.skipped_waiting = deque()
    s.running = []
    s._fifo_on = True
    s._fifo_order = []
    s._fifo_head = 0
    s._fifo_step_skipped = set()
    s._kv_oversize_policy = pbp.OVERSIZE_SKIP
    s._kv_oversize_seen = set()
    s._kv_oversize_count = 0
    s._sib_hold = False
    s._sib_max_s = 0.0
    s._long_cap = 0
    s._paw_max_inflight_loads = 0
    s._spec_decode_step_blocks = lambda: 1
    s._inflight_prefills = set()
    s._request_remaining_blocks = lambda r: 2
    pool.partition_reserved_blocks = s._partition_inflight_reserved_blocks

    base_cls = PrefixAwareScheduler.__mro__[2]
    with patch.object(base_cls, "_handle_blocked_waiting_request", create=True, return_value=True):
        # 29 of 32 inflight slots already full -> reserve=4 -> cap for bypassed = 28 -> young BLOCKED!
        s._tpu_kv_load_pacing = [4, 0, 32, 29]
        s._fifo_begin_step()
        assert s._handle_blocked_waiting_request(r_giant) is False
        assert s._handle_blocked_waiting_request(r_young) is False

        # Negative control: when only 20 of 32 inflight slots used -> young IS allowed!
        s._tpu_kv_load_pacing = [4, 0, 32, 20]
        s._fifo_begin_step()
        assert s._handle_blocked_waiting_request(r_giant) is False
        assert s._handle_blocked_waiting_request(r_young) is True


def test_drain_partition_selection_prefers_running_over_kv_fetch_partitions():
    """Guard 3: when selecting a drain partition for a giant request, prefer a
    partition with 0 pending WAITING_FOR_REMOTE_KVS requests (guaranteed to
    drain via Running decode steps) over one with more free blocks held by
    pending KV fetches waiting on Prefill."""
    pool = _make_pool(partitions=4, blocks_per_partition=100, watermark_blocks=5)
    # p0 has 45 free blocks, 1 pending KV fetch (might be waiting on Prefill).
    # p2 has 40 free blocks, 0 pending KV fetches (100% actively Running).
    for p, used in ((0, 55), (1, 70), (2, 60), (3, 70)):
        pool.owner[f"r{p}"] = p
        pool.requests[p] = 1
        _consume_blocks(pool, p, used)

    kv_fetches = {0: 1, 1: 1, 2: 0, 3: 1}
    pool.partition_inflight_kv_fetches = lambda p: kv_fetches[p]

    giant = _req("giant_drain", 80 * 128)
    assert pool.can_admit_or_reserve_drain(giant, reserve_blocks=1) is False
    # Must choose p2 (0 KV fetches, guaranteed to drain) instead of p0 (45 free, 1 KV fetch)!
    assert pool._drain_targets["giant_drain"] == 2
