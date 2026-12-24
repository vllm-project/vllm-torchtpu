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
"""Host tier readback integrity check (VLLM_TPU_OFFLOAD_TIER_CHECK), on CPU.

Covers offload/tier_check.py and its TieredOffloadingManager / connector wiring.
"""

from types import SimpleNamespace as NS

import pytest
import torch

from tests.offload.test_raiden_store_offload import FAKE_STORE_TYPES, FakeKVCacheStore
from tests.offload.test_tier_classes import MAIN, PLE, _ctx, _key, _resident, _sub


def _cpu_rows(region, first, count):
    row_bytes = region.shape[-2] * region.shape[-1] * region.element_size()
    rows = region.view(torch.uint8).reshape(-1, row_bytes)
    return rows[first : first + count].numpy()


def test_check_digest_covers_only_the_bytes_a_class_moves():
    from vllm_torchtpu.offload.tier_check import TierCheck

    gen = torch.Generator().manual_seed(0)
    shape = (6, 8, 1, 4, 256)  # 6 blocks of 8 rows of 1,024 B
    regions = [
        torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen).view(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    ]
    reads = []

    def reader(region, first, count):
        reads.append((first, count))
        return _cpu_rows(region, first, count)

    check = TierCheck(
        {"main": regions, "keys": regions}, {"main": 8192, "keys": 2048}, 0, reader
    )
    page = lambda r, b: regions[r].view(torch.uint8)[b].reshape(-1)  # noqa: E731
    check.run([("main", b"m", 1), ("keys", b"k", 2)], [])
    # a whole-page restore of block 1 into block 4: equal
    for r in range(2):
        page(r, 4).copy_(page(r, 1))
    # the keys class moves the leading 2,048 B only: restore those into block 5
    for r in range(2):
        page(r, 5)[:2048].copy_(page(r, 2)[:2048])
    check.run([], [("main", b"m", 4), ("keys", b"k", 5)])
    assert check.take_counts() == {"main": [1, 0, 0, 0], "keys": [1, 0, 0, 0]}
    assert (16, 2) in reads and (40, 2) in reads  # row 8b, 2 rows, for the keys class
    # one changed byte in what was moved, or the keys landing one row off
    page(1, 4)[5000] ^= 0xFF
    for r in range(2):
        page(r, 3)[1024:3072].copy_(page(r, 2)[:2048])
    check.run([], [("main", b"m", 4), ("keys", b"k", 3), ("keys", b"never", 0)])
    assert check.take_counts() == {"main": [1, 1, 0, 0], "keys": [1, 1, 1, 0]}


def test_check_forgets_a_saved_block_that_a_same_step_load_overwrites():
    """a victim's source block is also a load destination of the same
    step; the load can land before the workers read the block for the victim's
    digest. Such entries go out as block -1, the workers drop the key's digest, and
    the key's later restore counts as missing, not mismatched."""
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
    from vllm_torchtpu.offload.tier_check import TierCheck

    gen = torch.Generator().manual_seed(3)
    shape = (6, 8, 1, 4, 256)
    region = torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen).view(
        torch.float8_e4m3fn
    )
    page = lambda b: region.view(torch.uint8)[b].reshape(-1)  # noqa: E731
    check = TierCheck({"main": [region]}, {"main": 8192}, 0, _cpu_rows)
    # Pre-populate b"y" with an earlier digest so block -1 must actually pop it.
    check.run([("main", b"y", 0)], [])
    saved_y = page(2).clone()  # Raiden saved victim Y from block 2 ...
    page(2).copy_(page(4))  # ... then this step's load of X landed in block 2
    sched = NS()
    stores = TPURaidenOffloadingScheduler._unhashable_as_forget(
        sched, [("main", b"y", 2), ("main", b"z", 3)], {2, 5}
    )
    assert stores == [("main", b"y", -1), ("main", b"z", 3)]
    assert sched._tier_check_unhashed == {"main": 1}
    check.run(stores, [])
    assert b"y" not in check._digests
    page(1).copy_(saved_y)  # Y restored, byte for byte, into block 1
    page(0).copy_(page(3))  # Z restored into block 0
    check.run([], [("main", b"y", 1), ("main", b"z", 0)])
    assert check.take_counts() == {"main": [1, 0, 1, 0]}  # Z compared, Y missing

    # Without the filter Y's digest would be of X's bytes: a false mismatch.
    unfiltered = TierCheck({"main": [region]}, {"main": 8192}, 0, _cpu_rows)
    page(2).copy_(page(4))
    unfiltered.run([("main", b"y", 2)], [])
    unfiltered.run([], [("main", b"y", 1)])
    assert unfiltered.take_counts() == {"main": [1, 1, 0, 0]}


def test_tier_check_requires_dma_row_gather_at_startup(monkeypatch):
    from vllm_torchtpu.offload import model_hooks
    from vllm_torchtpu.offload.tier_check import TierCheck

    monkeypatch.setattr(model_hooks, "_DMA_ROW_GATHER", None)
    monkeypatch.setattr(model_hooks, "_AUTO_REGISTERED", True)
    region = torch.zeros((2, 4, 1, 4, 256), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="No DMA row gather"):
        TierCheck({"main": [region]}, {"main": 4096}, 0)


def test_tiered_manager_check_bookkeeping():
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass("ple", 1, "ple", (PLE,), one, 100),
    )
    plan = TierPlan(classes, budget=0, ratio=2.0, token_blocks=8, checkpoints=4)
    stores = {c.name: FakeKVCacheStore() for c in classes}
    managers = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=plan.capacity(c),
            offload_logical_blocks_capacity=plan.capacity(c),
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=0,
            raiden_job_name=f"test-{c.name}",
            track_held=True,
            store=stores[c.name],
            store_types=FAKE_STORE_TYPES,
        )
        for c in classes
    ]
    tier = TieredOffloadingManager(plan, managers, check=True)
    m1, m2, m3, p1 = _key(1, MAIN), _key(2, MAIN), _key(3, MAIN), _key(1, PLE)

    # m1 is already resident; only newly saved m2 should be reported.
    _resident(stores["main"], m1)
    tier.submit_store_job(10, [m1, m2], [20, 21])
    stores["main"].complete_save([_sub(m2)])
    (done,) = tier.poll_finished_jobs()
    assert done.success
    c_stores, c_loads = tier.take_check_requests()
    assert c_stores == [("main", m2, 21)] and c_loads == []

    # A failed store reports nothing.
    stores["main"].fail_save = True
    tier.submit_store_job(11, [m3], [22])
    (done,) = tier.poll_finished_jobs()
    stores["main"].fail_save = False
    assert not done.success
    assert tier.take_check_requests() == ([], [])

    _resident(stores["ple"], p1)
    spec = tier.prepare_load([m2, p1], _ctx("r1"))
    assert spec.pinned
    tier.submit_load_job(12, spec.keys, [30, 31], "r1")
    stores["main"].complete_load([_sub(m2)])
    stores["ple"].complete_load([_sub(p1)])
    (done,) = tier.poll_finished_jobs()
    assert done.success
    c_stores, c_loads = tier.take_check_requests()
    assert c_stores == [] and set(c_loads) == {("main", m2, 30), ("ple", p1, 31)}


def test_check_bf16_two_byte_region_and_error_and_unknown_class(monkeypatch):
    import jax.numpy as jnp

    from vllm_torchtpu.offload import model_hooks
    from vllm_torchtpu.offload.tier_check import TierCheck, read_rows_fn

    # Verify 2-byte (bfloat16) regions hash full byte width and detect 1-byte flips.
    gen = torch.Generator().manual_seed(7)
    # 4 blocks, 4 rows of (4, 128) bf16 = 4 * 128 * 2 = 1024 B/row -> 4096 B/block.
    raw_u8 = torch.randint(0, 256, (4, 4, 4, 256), dtype=torch.uint8, generator=gen)
    region = raw_u8.view(torch.bfloat16)
    assert region.shape == (4, 4, 4, 128) and region.element_size() == 2

    check = TierCheck({"gdn": [region]}, {"gdn": 4096}, 0, _cpu_rows)
    check.run([("gdn", b"k1", 0), ("absent_class", b"ignored", 0)], [])
    raw_u8[1].copy_(raw_u8[0])
    check.run([], [("gdn", b"k1", 1), ("absent_class", b"ignored", 1)])
    assert check.take_counts() == {"gdn": [1, 0, 0, 0]}

    # Flip a byte in the upper half of a row (> S*L = 512) to prove all 2*S*L bytes
    # are covered.
    raw_u8[1, 0, 0, 200] ^= 0xFF
    check.run([], [("gdn", b"k1", 1)])
    assert check.take_counts() == {"gdn": [1, 1, 0, 0]}

    # Verify read_rows_fn bitcasts bf16 to uint8 with byte-scaled minor dim.
    seen_shapes = []

    def _fake_gather(arr, idx, out_dtype=None, interpret=False):
        seen_shapes.append((arr.shape, arr.dtype, out_dtype))
        return arr[idx]

    monkeypatch.setattr(model_hooks, "_DMA_ROW_GATHER", _fake_gather)
    monkeypatch.setattr(model_hooks, "_AUTO_REGISTERED", True)
    fn = read_rows_fn()
    out = fn(jnp.zeros((4, 4, 4, 128), dtype=jnp.bfloat16), jnp.array([0, 1]))
    assert seen_shapes == [((16, 4, 256), jnp.uint8, jnp.uint8)]
    assert out.shape == (2, 4, 256) and out.dtype == jnp.uint8

    # Verify _error catches reader failures on both store and load without raising.
    def _boom(reg, first, count):
        raise RuntimeError("dma failed")

    bad = TierCheck({"gdn": [region]}, {"gdn": 4096}, 0, _boom)
    bad._digests[b"k2"] = b"x" * 16
    bad.run([("gdn", b"k1", 0)], [("gdn", b"k2", 1)])
    assert bad.take_counts() == {"gdn": [0, 0, 0, 2]}

    # Failed re-save readback clears stale digest (load counts missing, not mismatched).
    fail_read = False

    def _flaky_rows(reg, first, count):
        if fail_read:
            raise RuntimeError("transient readback error")
        return _cpu_rows(reg, first, count)

    stale = TierCheck({"gdn": [region]}, {"gdn": 4096}, 0, _flaky_rows)
    stale.run([("gdn", b"k_resave", 0)], [])
    assert b"k_resave" in stale._digests
    fail_read = True
    stale.run([("gdn", b"k_resave", 1)], [])
    assert b"k_resave" not in stale._digests
    assert stale.take_counts() == {"gdn": [0, 0, 0, 1]}
    fail_read = False
    stale.run([], [("gdn", b"k_resave", 1)])
    assert stale.take_counts() == {"gdn": [0, 0, 1, 0]}


def test_build_tier_check_selects_whole_storage_and_rejects_missing(monkeypatch):
    from vllm.distributed import parallel_state
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    from vllm_torchtpu.offload import model_hooks
    from vllm_torchtpu.offload.raiden_connector import _build_tier_check
    from vllm_torchtpu.offload.tier_classes import TierClass, TierPlan

    monkeypatch.setattr(parallel_state, "get_world_group", lambda: NS(rank_in_group=3))
    monkeypatch.setattr(model_hooks, "_DMA_ROW_GATHER", lambda *a, **k: None)
    monkeypatch.setattr(model_hooks, "_AUTO_REGISTERED", True)

    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            NS(
                size=2048,
                layers=["l0"],
                shared_by=["l0"],
                offset=0,
                block_stride=512,
                layer_stride=2048,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["l0"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
                ),
            )
        ],
    )
    plan = TierPlan(
        (TierClass("main", 0, "main", (0,), ((0,),), 256),),
        budget=0,
        ratio=1.0,
        token_blocks=4,
        checkpoints=0,
    )
    whole = torch.zeros((4, 2, 16), dtype=torch.uint8)
    split_view = whole[:, :1, :]
    worker = NS(kv_cache_config=kv_cache_config, spec=NS(tier_plan=plan))

    tc = _build_tier_check(worker, {"l0": [split_view, whole]}, [{0}])
    assert tc._regions == {"main": [whole]}
    assert tc._live == {"main": 256}
    assert tc._rank == 3

    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_CHECK"):
        _build_tier_check(worker, {"l0": [split_view]}, [{0}])


def test_worker_meta_aggregate_and_update_connector_output():
    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingWorkerMetadata,
        TPURaidenOffloadingConnector,
        TPURaidenOffloadingScheduler,
    )

    # Two ranks build worker metadata via build_connector_worker_meta, then aggregate.
    def _make_worker(counts):
        w = object.__new__(TPURaidenOffloadingConnector)
        w._completed_jobs = {}
        w._fenced_jobs = {}
        w._unpacked_jobs = {}
        w._tier_check = NS(take_counts=lambda: dict(counts))
        return w

    m0 = _make_worker({"main": [2, 1, 0, 0]}).build_connector_worker_meta()
    m1 = _make_worker(
        {"main": [3, 0, 1, 0], "ple": [1, 0, 0, 1]}
    ).build_connector_worker_meta()
    assert isinstance(m0, RaidenOffloadingWorkerMetadata)
    assert isinstance(m1, RaidenOffloadingWorkerMetadata)
    agg = m0.aggregate(m1)
    assert agg.tier_check == {"main": [5, 1, 1, 0], "ple": [1, 0, 0, 1]}

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._staged = None
    sched._fence_pending = {}
    sched._req_status = {}
    sched._current_batch_load_jobs = {}
    sched._jobs_to_flush = set()
    sched._raiden_manager = NS(poll_finished_jobs=lambda: [])
    # Patch base update_connector_output so we only exercise the TPU accumulation.
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    orig = OffloadingConnectorScheduler.update_connector_output
    try:
        OffloadingConnectorScheduler.update_connector_output = lambda self, out: None
        sched.update_connector_output(NS(kv_connector_worker_meta=agg))
        sched.update_connector_output(NS(kv_connector_worker_meta=m0))
    finally:
        OffloadingConnectorScheduler.update_connector_output = orig
    assert sched._tier_check_totals == {"main": [7, 2, 1, 0], "ple": [1, 0, 0, 1]}


def test_tier_check_spec_env_validation_and_build_tier_manager(monkeypatch):
    from unittest.mock import MagicMock

    from vllm_torchtpu.offload import model_hooks, raiden_store
    from vllm_torchtpu.offload.raiden_store import TPURaidenStoreOffloadingSpec
    from vllm_torchtpu.offload.tier_classes import TierClass, TierPlan

    # 1. VLLM_TPU_OFFLOAD_TIER_CHECK=1 without VLLM_TPU_OFFLOAD_TIER_CLASSES=1 raises.
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_CHECK", "1")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_CLASSES", "0")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", "0")
    vllm_config = MagicMock()
    vllm_config.additional_config = {}
    vllm_config.model_config.is_hybrid = False
    vllm_config.parallel_config.data_parallel_rank = 0
    kv_cache_config = MagicMock()
    kv_cache_config.kv_cache_groups = []
    config = MagicMock()
    config.cache.blocks_per_chunk = 1
    config.parallel.dcp_size = 1
    config.parallel.pcp_size = 1
    config.parallel.world_size = 1
    config.parallel.pp_size = 1
    config.extra_config = {"cpu_bytes_to_use": 1024 * 1024}
    config.worker_kv_bytes_per_block = 1024
    config.groups = []
    monkeypatch.setattr(
        raiden_store, "resolve_kernel_geometry", lambda *a, **k: (16, (1, 1), None, 16)
    )
    monkeypatch.setattr(
        raiden_store, "resolve_block_major_contract", lambda *a, **k: None
    )
    monkeypatch.setattr(
        raiden_store, "derive_offload_namespace", lambda *a, **k: b"test_ns"
    )
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_CLASSES=1"):
        TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)

    # 2. _build_tier_plan rejects VLLM_TPU_OFFLOAD_TIER_CHECK=1 with merged keys.
    monkeypatch.setattr(
        model_hooks, "get_offload_hooks", lambda cfg: NS(tier_group_kind=None)
    )
    monkeypatch.setattr(
        raiden_store, "recorded_worker_kv_cache_configs", lambda: [kv_cache_config]
    )
    spec = object.__new__(TPURaidenStoreOffloadingSpec)
    spec.global_registry_address = None
    spec.kv_pool_group = None
    spec.storage_config = None
    spec.block_major_contract = None
    spec.staging_blocks = 0
    spec._merged_key_row_bytes = lambda cfg: 256
    with pytest.raises(ValueError, match="merged compressed keys"):
        spec._build_tier_plan(NS(groups=[]), vllm_config, 1024 * 1024)

    # 3. build_tier_manager forwards check=True from VLLM_TPU_OFFLOAD_TIER_CHECK=1.
    one = ((0,),)
    classes = (TierClass("main", 0, "main", (MAIN,), one, 100),)
    plan = TierPlan(classes, budget=0, ratio=1.0, token_blocks=4, checkpoints=0)
    spec.tier_plan = plan
    spec.device_block_size_factor = 1
    spec.raiden_job_name = "test"
    spec.store_server_ip = None
    spec.key_namespace = ""
    spec.dp_rank = 0
    spec.tier_controller_port = lambda c: 0
    mgr = spec.build_tier_manager(
        stores=[FakeKVCacheStore()], store_types=FAKE_STORE_TYPES
    )
    assert mgr._check is not None
