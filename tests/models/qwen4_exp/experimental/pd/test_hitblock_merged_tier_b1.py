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
"""Host tier classes over merged compressed keys (CPU).

With ``QWEN4_EXP_MERGE_COMPRESSED_K=1`` the served prefill has no keys group:
block ``b``'s keys sit after the ``N`` scheduler pages of each main-KV carrier,
at byte ``N * page + b * key``. The host tier then adds a mirrored ``keys``
class over the main-KV groups and regions whose block ``b`` is key row
``8 N + b``, and registration covers the carriers' ``N + R`` pages.
"""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_tier_classes import (
    SERVED_BUDGET,
    _register,
    _served,
    _spec,
    _spec_config,
    _vllm_config,
)
from tests.offload.test_raiden_store_offload import (
    FAKE_STORE_TYPES,
    FakeKVCacheStore,
)
from tests.offload.test_tier_classes import (
    KEY_ROW,
    MAIN,
    PAGE,
    _ctx,
    _key,
    _resident,
)


@pytest.fixture
def merged(monkeypatch):
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.delenv("QWEN4_EXP_PACK_COMPRESSED_K", raising=False)
    monkeypatch.delenv("QWEN4_EXP_PACK_MAIN_KV", raising=False)
    monkeypatch.delenv("QWEN4_EXP_PP_LOGICAL_BLOCKS_FACTOR", raising=False)
    monkeypatch.setenv("QWEN4_EXP_MERGE_COMPRESSED_K", "1")
    # The served env keeps this on; merged keys take key rows regardless.
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", "1")


def _managers(spec):
    stores = [FakeKVCacheStore() for _ in spec.tier_plan.classes]
    return spec.build_tier_manager(stores, FAKE_STORE_TYPES).managers


def _plan(monkeypatch):
    cfg, layout, stages, kvc = _served(monkeypatch, key_rows=True)
    assert layout.merged_compressed
    spec = _spec(monkeypatch, cfg, stages, kvc)
    return cfg, layout, stages, kvc, spec


def test_merged_plan_keeps_the_served_table_with_keys_on_the_main_groups(
    monkeypatch, merged
):
    from vllm_torchtpu.offload.tier_classes import check_served_plan

    _, layout, stages, kvc, spec = _plan(monkeypatch)
    plan = spec.tier_plan
    nb = stages[0].num_blocks
    by_name = {c.name: c for c in plan.classes}
    assert [c.name for c in plan.classes] == ["main", "keys", "gdn-ab", "gdn-c", "ple"]
    assert [c.index for c in plan.classes] == [0, 1, 2, 3, 4]
    check_served_plan(plan)
    main, keys = by_name["main"], by_name["keys"]
    assert all(
        not name.endswith(".compressed_k")
        for g in kvc.kv_cache_groups
        for name in g.layer_names
    )
    assert keys.mirror is True
    assert keys.groups == main.groups and keys.worker_regions == main.worker_regions
    assert (keys.row_bytes, keys.rows_per_page) == (KEY_ROW, 1)
    assert layout.page_bytes // layout.compressed_columns_per_page == KEY_ROW
    assert keys.row_offset == 8 * nb
    assert main.row_offset == 0
    assert {c.name: c.bytes_per_entry for c in plan.classes} == {
        "main": 12 * PAGE,
        "keys": 12 * KEY_ROW,
        "gdn-ab": 12 * PAGE,
        "gdn-c": 12 * PAGE,
        "ple": PAGE,
    }
    assert spec.tier_plan.budget == SERVED_BUDGET
    managers = _managers(spec)
    assert managers[1]._expand_device_blocks([0, 3]) == [8 * nb, 8 * nb + 3]
    assert managers[0]._expand_device_blocks([0, 3]) == [0, 3]


def _register_stage(monkeypatch, cfg, stages, kvc, rank, regions):
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _stage_caches,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import (
        _fake_tpu_sync,
    )
    from vllm.distributed import parallel_state

    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

    stage = stages[rank]
    spec = raiden_store.TPURaidenStoreOffloadingSpec(
        _spec_config(kvc, stages), _vllm_config(cfg), stage
    )
    caches, _ = _stage_caches(stage, regions)
    (canonical,) = _register(stage, caches, spec.vllm_config)
    registered = []
    modules, sys = _fake_tpu_sync(registered)
    with (
        patch.dict(sys.modules, modules),
        patch.object(
            RaidenStoreOffloadingWorker, "_controller_reachable", return_value=True
        ),
        patch.object(
            parallel_state, "get_world_group", return_value=NS(rank_in_group=rank)
        ),
    ):
        worker = spec.get_worker(canonical)
        for class_worker in worker.workers.values():
            class_worker._register_thread.join(timeout=10)
    by_port = {kw["raiden_controller_address"]: tensors for tensors, kw in registered}
    worker.shutdown()
    return spec, canonical, by_port


def _round_trip(spec, by_port, managers, src, dst):
    """Emulate Raiden's copy on registered views: store ``src``, load into ``dst``."""
    for c in spec.tier_plan.classes:
        tensors = by_port.get(f"127.0.0.1:{spec.tier_controller_port(c)}")
        if not tensors:
            continue
        (row_src,) = managers[c.index]._expand_device_blocks([src])
        (row_dst,) = managers[c.index]._expand_device_blocks([dst])
        for (t,) in tensors:
            host = t[row_src].clone()
            t[row_dst] = host


def test_merged_keys_round_trip_through_the_class_row_views(monkeypatch, merged):
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import pool_regions
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

    cfg, layout, stages, kvc, plan_spec = _plan(monkeypatch)
    nb = stages[0].num_blocks
    rows = nb + layout.compressed_region_pages(nb)
    assert rows > nb
    main_class = next(c for c in plan_spec.tier_plan.classes if c.name == "main")
    rank = next(r for r, regs in enumerate(main_class.worker_regions) if len(regs) == 2)
    assert pool_regions(stages[rank]) == 2
    gen = torch.Generator().manual_seed(3)
    regions = [
        torch.randint(
            0, 256, (rows, 3200, 1, 4, 256), generator=gen, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        for _ in range(pool_regions(stages[rank]))
    ]
    spec, canonical, by_port = _register_stage(
        monkeypatch, cfg, stages, kvc, rank, regions
    )
    assert all(t.tensor.shape == (rows, PAGE) for t in canonical.tensors)
    keys = next(c for c in spec.tier_plan.classes if c.name == "keys")
    for (t,) in by_port[f"127.0.0.1:{spec.tier_controller_port(keys)}"]:
        assert t.shape == (8 * rows, KEY_ROW) and t.storage_offset() == 0

    def page(region, b):
        return region.view(torch.uint8).reshape(rows, PAGE)[b].clone()

    def key(region, b):
        flat = region.view(torch.uint8).reshape(-1)
        return flat[nb * PAGE + b * KEY_ROW : nb * PAGE + (b + 1) * KEY_ROW].clone()

    src, dst = 3, 11
    want = [(page(r, src), key(r, src)) for r in regions]
    managers = _managers(spec)
    _round_trip(spec, by_port, managers, src, dst)
    for r, (main_kv, keys_kv) in zip(regions, want):
        assert torch.equal(page(r, dst), main_kv)
        assert torch.equal(key(r, dst), keys_kv)

    # Planted control: the unmerged key-row mapping (row 8 * b, no offset)
    # copies the leading bytes of main-KV page b, not b's merged keys.
    stale = [key(r, 17) for r in regions]
    unmerged = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=1,
            offload_logical_blocks_capacity=1,
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=0,
            raiden_job_name="t",
            device_row_stride=8 if c.mirror else c.rows_per_page,
            store=FakeKVCacheStore(),
            store_types=FAKE_STORE_TYPES,
        )
        for c in spec.tier_plan.classes
    ]
    _round_trip(spec, by_port, unmerged, src, 17)
    assert all(torch.equal(key(r, 17), s) for r, s in zip(regions, stale))
    assert not any(torch.equal(key(r, 17), k) for r, (_, k) in zip(regions, want))


def test_a_merged_main_key_hits_only_where_both_classes_hold_it():
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass(
            "keys", 1, "keys", (MAIN,), one, 100 // 8, 1, mirror=True, row_offset=8 * 40
        ),
    )
    plan = TierPlan(classes, budget=0, ratio=2.0, token_blocks=16, checkpoints=8)
    stores = [FakeKVCacheStore() for _ in classes]
    managers = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=16,
            offload_logical_blocks_capacity=16,
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=0,
            raiden_job_name=f"t-{c.name}",
            device_row_stride=c.rows_per_page,
            device_row_offset=c.row_offset,
            track_held=True,
            store=s,
            store_types=FAKE_STORE_TYPES,
        )
        for c, s in zip(classes, stores)
    ]
    tier = TieredOffloadingManager(plan, managers)
    key = _key(1, MAIN)
    assert tier.classes_of(key) == (0, 1)
    _resident(stores[0], key)
    assert tier.lookup(key, _ctx()).name == "MISS"
    _resident(stores[1], key)
    assert tier.lookup(key, _ctx()).name == "HIT"
    assert managers[1]._expand_device_blocks([2]) == [8 * 40 + 2]


def test_merged_keys_refuse_a_finer_hit_unit():
    from vllm_torchtpu.models.qwen4_exp.experimental.config import (
        check_merged_hit_unit,
    )

    merged_layout = NS(merged_compressed=True, block_size=3200)
    with pytest.raises(ValueError, match="refuses --prefix-match-unit=640"):
        check_merged_hit_unit(merged_layout, 640)
    check_merged_hit_unit(merged_layout, None)
    check_merged_hit_unit(merged_layout, 3200)
    check_merged_hit_unit(NS(merged_compressed=False, block_size=3200), 640)
