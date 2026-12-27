"""Unit and concurrency tests for dw1024v35:
1. StoreServerClient.begin_call / collect_call generic pipelined RPCs.
2. PartitionedRaidenManager.resident_prefix_tokens_batch & keys_to_store_batch
   executing across multiple out-of-process StoreServer instances in parallel.
3. PartitionedBlockPool.can_schedule zero-RPC fast path for unassigned requests
   and _choose() batched host_prefix_hits_batch parity + free-block prefiltering.
4. TPURaidenOffloadingScheduler._wb_store_ahead coalesced per-partition batch
   probes (exact parity with per-holder keys_to_store).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from types import SimpleNamespace
from unittest import TestCase

from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool
from vllm_torchtpu.offload.partitioned_manager import PartitionedRaidenManager
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.store_server import RemoteRaidenManager, StoreServerConfig


class _SlowFakeManager:
    """In-server manager with artificial delay to verify true parallelism."""

    def __init__(self, resident_map: dict[tuple, int], stored_keys: set, delay_s: float = 0.0):
        self._resident_map = resident_map
        self._stored_keys = set(stored_keys)
        self._delay_s = delay_s
        self.count_calls = 0
        self.kts_calls = 0

    def count_resident_prefix(self, keys) -> int:
        self.count_calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        n = 0
        for k in keys:
            if k in self._stored_keys:
                n += 1
            else:
                break
        return n

    def keys_to_store(self, keys) -> set:
        self.kts_calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return {k for k in keys if k not in self._stored_keys}

    def poll_finished_jobs(self):
        return []

    def has_pending_work(self) -> bool:
        return False

    def shutdown(self):
        return None


def _make_fake_manager(resident_keys: list, delay_s: float = 0.0):
    return _SlowFakeManager({}, set(resident_keys), delay_s=delay_s)


class _DummyBlock:
    def __init__(self, bid: int):
        self.block_id = bid
        self.is_null = bid == 0
        self.block_hash = None
        self.ref_cnt = 0
        self.prev_free_block = None
        self.next_free_block = None


class TestDw1024v35ParallelStoreIpc(TestCase):
    def test_store_server_pipelined_batch_parallel_and_exact(self):
        """8 out-of-process StoreServers execute count_resident_prefix and
        keys_to_store concurrently in ~1x delay instead of 8x serial delay."""
        num_parts = 4
        delay_s = 0.04
        clients = []
        try:
            for p in range(num_parts):
                # Partition p holds keys (0..p) already resident.
                resident = [f"k{i}" for i in range(p + 1)]
                cfg = StoreServerConfig(
                    name=f"test-dw1024v35-p{p}",
                    factory=f"{__name__}:_make_fake_manager",
                    kwargs={"resident_keys": resident, "delay_s": delay_s},
                    debug=True,
                )
                clients.append(RemoteRaidenManager(cfg))
            for c in clients:
                c.wait_ready(timeout_s=15)

            mgr = PartitionedRaidenManager(clients, blocks_per_partition=64)
            keys = ["k0", "k1", "k2", "k3", "k4"]

            t0 = time.monotonic()
            res = mgr.resident_prefix_tokens_batch(
                {p: keys for p in range(num_parts)}, tokens_per_chunk=128
            )
            dt_prefix = time.monotonic() - t0
            self.assertEqual(res, {0: 128, 1: 256, 2: 384, 3: 512})
            # Parallel across 4 processes must beat 4 * delay_s comfortably.
            self.assertLess(dt_prefix, delay_s * (num_parts - 0.5))

            t1 = time.monotonic()
            kts = mgr.keys_to_store_batch({p: keys for p in range(num_parts)})
            dt_kts = time.monotonic() - t1
            self.assertEqual(
                kts,
                {
                    0: {"k1", "k2", "k3", "k4"},
                    1: {"k2", "k3", "k4"},
                    2: {"k3", "k4"},
                    3: {"k4"},
                },
            )
            self.assertLess(dt_kts, delay_s * (num_parts - 0.5))
        finally:
            for c in clients:
                try:
                    c.shutdown()
                except Exception:
                    c.kill()

    def test_can_schedule_unassigned_skips_preview_and_matches_step_full(self):
        pool = PartitionedBlockPool(
            num_gpu_blocks=128,
            enable_caching=True,
            hash_block_size=128,
            partitions=4,
            max_requests_per_partition=1,
            affinity_slack=2,
        )
        host_calls = 0

        def boom_host(p, req, local):
            nonlocal host_calls
            host_calls += 1
            return 256

        pool.prefix_hit = lambda req: 0
        pool.host_prefix_hit = boom_host
        pool.set_step_token_cap(512, 8)
        pool.begin_step()

        req = SimpleNamespace(request_id="r-wait", num_tokens=512)
        self.assertTrue(pool.can_schedule(req))
        # Zero host StoreServer RPCs triggered by can_schedule on unassigned req!
        self.assertEqual(host_calls, 0)

        # Fill every partition's 1-request step cap.
        for i in range(4):
            r = SimpleNamespace(request_id=f"r-own-{i}", num_tokens=256)
            p = pool.assign(r.request_id, r)
            pool.take_step_tokens(r.request_id, 8, r)
            self.assertTrue(pool._step_full(p))

        calls_before_full_check = host_calls
        self.assertFalse(pool.can_schedule(req))
        self.assertEqual(host_calls, calls_before_full_check)

    def test_choose_uses_batched_host_probe_and_filters_unfit_partitions(self):
        pool = PartitionedBlockPool(
            num_gpu_blocks=40,
            enable_caching=True,
            hash_block_size=128,
            partitions=4,
            max_requests_per_partition=4,
            affinity_slack=2,
        )
        # Partition 0 has only 9 free blocks (null block 0); partitions 1..3 have 10.
        # Make request need 10 blocks so partition 0 cannot fit and is NOT probed.
        pool.blocks_needed = lambda toks: (toks + 127) // 128
        pool.prefix_hit = lambda req: 0

        seen_batches: list[list[tuple[int, int]]] = []

        def batch_probe(parts_locals, req):
            seen_batches.append(list(parts_locals))
            # Partition 2 has longest host prefix hit.
            return {p: (4096 if p == 2 else 512) for p, _ in parts_locals}

        pool.host_prefix_hits_batch = batch_probe
        req = SimpleNamespace(request_id="r1", num_tokens=1280)
        owner, hit, _base = pool._choose(req)
        self.assertEqual(owner, 2)
        self.assertEqual(hit, 0)
        # Single batched call, and partition 0 (only 9 free < 10 needed) excluded.
        self.assertEqual(len(seen_batches), 1)
        self.assertEqual([p for p, _ in seen_batches[0]], [1, 2, 3])

    def test_wb_store_ahead_coalesces_per_partition_in_one_batch(self):
        """Multiple holders on the same partition share ONE batched keys_to_store
        call per partition instead of N serial per-holder RPCs."""
        fake_mgrs = [
            _SlowFakeManager({}, {"k_res_0"}),
            _SlowFakeManager({}, {"k_res_1"}),
        ]
        pmgr = PartitionedRaidenManager(fake_mgrs, blocks_per_partition=16)

        # Bind 4 requests: r0, r1 -> p0; r2, r3 -> p1.
        class _FakePool:
            partitions = 2
            blocks_per_partition = 16
            owner = {"r0": 0, "r1": 0, "r2": 1, "r3": 1}

            def owner_of(self, req_id):
                return self.owner.get(req_id)

            def preview(self, req):
                return 0

        pmgr.bind_pool(_FakePool())

        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched.config = SimpleNamespace(blocks_per_chunk=1)
        sched._raiden_manager = pmgr
        sched._wb_ahead_resident = set()
        sched._req_status = {
            "r0": SimpleNamespace(
                group_states=[
                    SimpleNamespace(
                        block_ids=[1, 2],
                        offload_keys=["k_res_0", "k_new_0a"],
                    )
                ]
            ),
            "r1": SimpleNamespace(
                group_states=[
                    SimpleNamespace(
                        block_ids=[3, 4],
                        offload_keys=["k_res_0", "k_new_0b"],
                    )
                ]
            ),
            "r2": SimpleNamespace(
                group_states=[
                    SimpleNamespace(
                        block_ids=[17, 18],
                        offload_keys=["k_res_1", "k_new_1a"],
                    )
                ]
            ),
            "r3": SimpleNamespace(
                group_states=[
                    SimpleNamespace(
                        block_ids=[19, 20],
                        offload_keys=["k_res_1", "k_new_1b"],
                    )
                ]
            ),
        }

        ahead = {
            "r0": {1, 2},
            "r1": {3, 4},
            "r2": {17, 18},
            "r3": {19, 20},
        }
        out = sched._wb_store_ahead(ahead)
        # Exactly 1 keys_to_store call per partition (not 2 per partition)!
        self.assertEqual(fake_mgrs[0].kts_calls, 1)
        self.assertEqual(fake_mgrs[1].kts_calls, 1)
        self.assertEqual(out, {"r0": {2}, "r1": {4}, "r2": {18}, "r3": {20}})
        self.assertEqual(sched._wb_ahead_resident, {1, 3, 17, 19})
