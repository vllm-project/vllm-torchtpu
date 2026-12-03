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
    rows = region.view(torch.uint8).reshape(-1, region.shape[-2] * region.shape[-1])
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
    saved_y = page(2).clone()  # Raiden saved victim Y from block 2 ...
    page(2).copy_(page(4))  # ... then this step's load of X landed in block 2
    sched = NS()
    stores = TPURaidenOffloadingScheduler._unhashable_as_forget(
        sched, [("main", b"y", 2), ("main", b"z", 3)], {2, 5}
    )
    assert stores == [("main", b"y", -1), ("main", b"z", 3)]
    assert sched._tier_check_unhashed == {"main": 1}
    check.run(stores, [])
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
    m1, m2, p1 = _key(1, MAIN), _key(2, MAIN), _key(1, PLE)

    tier.submit_store_job(10, [m1, m2], [20, 21])
    stores["main"].complete_save([_sub(m1), _sub(m2)])
    (done,) = tier.poll_finished_jobs()
    assert done.success
    c_stores, c_loads = tier.take_check_requests()
    assert c_stores == [("main", m1, 20), ("main", m2, 21)] and c_loads == []

    _resident(stores["ple"], p1)
    spec = tier.prepare_load([m1, p1], _ctx("r1"))
    assert spec.pinned
    tier.submit_load_job(12, spec.keys, [30, 31], "r1")
    stores["main"].complete_load([_sub(m1)])
    stores["ple"].complete_load([_sub(p1)])
    (done,) = tier.poll_finished_jobs()
    assert done.success
    c_stores, c_loads = tier.take_check_requests()
    assert c_stores == [] and set(c_loads) == {("main", m1, 30), ("ple", p1, 31)}
