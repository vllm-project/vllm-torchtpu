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
"""Qwen4Exp served-geometry host tier size-class tests on CPU.

Covers offload/tier_classes.py, offload/tier_check.py, and Qwen4Exp offload
region planning under the served PP8 geometry.
"""

import hashlib
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.kv_cache_interface import CircularBufferSpec, MambaSpec
from vllm.v1.kv_offload.base import make_offload_key

from tests.offload.test_raiden_store_offload import (
    FAKE_STORE_TYPES,
    FakeKVCacheStore,
)
from tests.offload.test_tier_classes import (
    GDN_A,
    GDN_B,
    GDN_C,
    KEY_ROW,
    KEYS,
    MAIN,
    PAGE,
    PLE,
    SERVED_BUDGET,
    SERVED_PARTITION,
    GiB,
    _cpu_rows,
)

# --------------------------------------------------------------


def _served(monkeypatch, classes=True, key_rows=False):
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import pp8_pool

    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "0")
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", SERVED_PARTITION)
    if classes:
        monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_CLASSES", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_OFFLOAD_TIER_CLASSES", raising=False)
    if key_rows:
        monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", raising=False)
    return pp8_pool(monkeypatch)


def _vllm_config(cfg):
    """The pool config the fixtures plan with, plus what the offloading spec reads."""
    cfg.model_config.is_hybrid = True
    cfg.model_config.architecture = "Qwen4ExpForConditionalGeneration"
    cfg.model_config.model = "Qwen/Qwen3.8-Flash-Next-FP8"
    cfg.model_config.revision = None
    cfg.model_config.quantization = "fp8"
    cfg.cache_config.prefix_caching_hash_algo = "sha256"
    cfg.cache_config.prefix_cache_retention_interval = None
    for name, value in dict(
        world_size=8,
        decode_context_parallel_size=1,
        data_parallel_rank=0,
        data_parallel_rank_local=0,
        data_parallel_index=0,
        cp_kv_cache_interleave_size=1,
        pipeline_parallel_size=8,
    ).items():
        setattr(cfg.parallel_config, name, value)
    cfg.kv_events_config = None
    cfg.num_hash_lookahead_tokens = 0
    return cfg


def _spec(monkeypatch, cfg, stages, kvc, cpu_bytes=SERVED_BUDGET, **extra):
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _pp8_offloading_config,
    )
    from vllm_torchtpu.offload import raiden_store

    monkeypatch.setattr(raiden_store, "_all_ranks_kv_bytes_per_block", None)
    monkeypatch.setattr(raiden_store, "_all_ranks_leaf_kv_cache_specs", None)
    monkeypatch.setattr(raiden_store, "_worker_kv_cache_configs", None, raising=False)
    raiden_store.record_all_ranks_kv_bytes_per_block(stages)
    raiden_store.record_all_ranks_leaf_kv_cache_specs(stages)
    config = _pp8_offloading_config(kvc, stages, cpu_bytes)
    config.extra_config.update(extra)
    return raiden_store.TPURaidenStoreOffloadingSpec(config, _vllm_config(cfg), kvc)


def _tier_scheduler(
    monkeypatch, stores=None, cpu_bytes=64 * GiB, victim_policy=False, single_store=None
):
    """The connector scheduler on the served groups, tier classes or one store."""
    from vllm_torchtpu.offload import victim
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    if victim_policy:
        monkeypatch.setenv(victim.POLICY_ENV, "victim")
        victim.deactivate()
    cfg, layout, stages, kvc = _served(monkeypatch, classes=single_store is None)
    spec = _spec(monkeypatch, cfg, stages, kvc, cpu_bytes=cpu_bytes)
    if single_store is None:
        stores = stores or [FakeKVCacheStore() for _ in range(5)]
        spec._manager = spec.build_tier_manager(stores, FAKE_STORE_TYPES)
    else:
        from tests.offload.test_raiden_store_offload import make_manager

        spec._manager = make_manager(
            single_store,
            device_block_size_factor=1,
            num_blocks=spec.offload_logical_blocks_capacity,
            world_size=8,
            key_namespace=spec.key_namespace,
        )
    sched = TPURaidenOffloadingScheduler(spec, spec.vllm_config, kvc)
    return sched, kvc, stores


def _turn_one(sched, kvc, boundaries=(3,)):
    """Prefills a 3-block-plus prompt; its blocks and checkpoints go to the store."""
    from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import BLOCK
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _request as request,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import (
        _Blocks,
        _tokens,
    )

    prompt = 3 * BLOCK + 5
    first = request("r1", _tokens(prompt, 0))
    sched.on_new_request(first)
    blocks = _Blocks()
    table, offloads = [], []
    for gid, group in enumerate(kvc.kv_cache_groups):
        if isinstance(group.kv_cache_spec, CircularBufferSpec):
            table.append(blocks.take(1))
        elif isinstance(group.kv_cache_spec, MambaSpec):
            ids = [0, 0, 0, 0]
            for boundary in boundaries:
                ids[boundary - 1] = blocks.take(1)[0]
                offloads.append((gid, ids[boundary - 1], boundary * BLOCK))
            table.append(ids)
        else:
            table.append(blocks.take(4))
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [NS(req_id="r1", block_ids=tuple(table))]
    output.num_scheduled_tokens = {"r1": prompt}
    output.total_num_scheduled_tokens = prompt
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids={"r1"},
        resolve_block_ids=lambda req_id: tuple(table),
        boundary_state_offloads={"r1": offloads},
    )
    return first, table, sched.build_connector_meta(output)


def _ack_fences(sched, meta):
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_torchtpu.offload.raiden_connector import RaidenOffloadingWorkerMetadata

    acks = RaidenOffloadingWorkerMetadata(
        completed_jobs={}, fenced_jobs={j: 8 for j in meta.fence_job_ids}
    )
    sched.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=acks))


def test_a_class_missing_its_partner_gives_a_shorter_hit_or_none(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import BLOCK
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _request as request,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import _tokens

    sched, kvc, stores = _tier_scheduler(monkeypatch)
    first, table, meta = _turn_one(sched, kvc, boundaries=(2, 3))
    _ack_fences(sched, meta)
    for store in stores:
        store.complete_save([h for c in store.calls_named("save") for h in c.args[0]])
    sched.build_connector_meta(SchedulerOutput.make_empty())
    assert not sched._raiden_manager.has_pending_work()
    # every class holds its part: main and keys 3 blocks, GDN A+B 2 x 2 checkpoints, GDN
    # C and PLE 2
    assert [len(s.entries) for s in stores] == [3, 3, 4, 2, 2]

    prefix = first.prompt_token_ids
    full = request("r2", prefix + _tokens(2000, 1))
    sched.on_new_request(full)
    assert sched.get_num_new_matched_tokens(full, 0) == (3 * BLOCK, True)

    # The keys class lost block 2's entry: the attention run is two blocks, and the hit
    # stops at the checkpoint there. Block 2's main KV is never loaded without its keys.
    namespace = sched._raiden_manager._key_namespace
    lost = _sub_of(first.block_hashes[2], KEYS, namespace)
    del stores[1].entries[lost]
    shorter = request("r3", prefix + _tokens(300, 2))
    sched.on_new_request(shorter)
    assert sched.get_num_new_matched_tokens(shorter, 0) == (2 * BLOCK, True)
    assert sched.host_resident_tokens(shorter, 0) == 2 * BLOCK

    # Block 1's keys gone as well: no checkpoint at boundary 1, so no hit.
    del stores[1].entries[_sub_of(first.block_hashes[1], KEYS, namespace)]
    none = request("r4", prefix + _tokens(300, 3))
    sched.on_new_request(none)
    assert sched.get_num_new_matched_tokens(none, 0) == (0, False)


def _sub_of(block_hash, group, namespace):
    return (
        namespace
        + bytes(make_offload_key(bytes(block_hash), group))
        + (0).to_bytes(4, "big")
    )


class _AutoSave(FakeKVCacheStore):
    def save(self, block_hashes, dst_raiden_id=None):
        ok = super().save(block_hashes, dst_raiden_id)
        if ok:
            self.complete_save(list(block_hashes))
        return ok


def _victims_of_turn_one(sched, first, table, kvc):
    """Report turn 1's blocks as evicted for reuse, freed long ago."""
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.offload import victim

    tap = sched._victim_tap
    old = tap.step
    evicted = {}
    for gid in kvc.prefix_cacheable_group_ids:
        if isinstance(kvc.kv_cache_groups[gid].kv_cache_spec, MambaSpec):
            evicted[(gid, 2)] = table[gid][2]
        else:
            evicted.update({(gid, c): table[gid][c] for c in range(3)})
    for block_id in evicted.values():
        tap.on_freed([block_id])
    tap.step = old + sched._victim_min_age
    for (g, c), block_id in evicted.items():
        tap.pending.append(
            victim.Victim(
                block_id,
                make_block_hash_with_group_id(first.block_hashes[c], g),
                tap.freed_at[block_id],
            )
        )
    return evicted


def test_a_drain_that_times_out_stops_the_engine_before_the_metadata_ships(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.offload import raiden_store, victim

    monkeypatch.setattr(raiden_store, "_DRAIN_TIMEOUT_S", 0.05)
    # Every class lands its saves at once except the keys class, which never completes.
    stores = [_AutoSave(), FakeKVCacheStore(), _AutoSave(), _AutoSave(), _AutoSave()]
    sched, kvc, _ = _tier_scheduler(monkeypatch, stores=stores, victim_policy=True)
    try:
        first, table, _ = _turn_one(sched, kvc)
        _victims_of_turn_one(sched, first, table, kvc)
        built = []
        with pytest.raises(
            RuntimeError, match="did not finish within the drain timeout"
        ):
            built.append(sched.build_connector_meta(SchedulerOutput.make_empty()))
        assert not built  # no metadata left the scheduler
        assert stores[1].calls_named("save") and stores[1]._saving
    finally:
        victim.deactivate()


def test_flag_off_a_drain_timeout_poisons_and_the_step_goes_on(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.offload import raiden_store, victim

    monkeypatch.setattr(raiden_store, "_DRAIN_TIMEOUT_S", 0.05)
    store = FakeKVCacheStore()  # never completes a save
    sched, kvc, _ = _tier_scheduler(monkeypatch, victim_policy=True, single_store=store)
    try:
        first, table, _ = _turn_one(sched, kvc)
        _victims_of_turn_one(sched, first, table, kvc)
        meta = sched.build_connector_meta(SchedulerOutput.make_empty())
        assert meta is not None and sched.telemetry["victim_store_failed"] == 1
        (admission,) = sched._raiden_manager._admissions.values()
        assert admission.poisoned
    finally:
        victim.deactivate()


def test_a_flush_drain_that_times_out_stops_the_engine(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.offload import raiden_store

    monkeypatch.setattr(raiden_store, "_DRAIN_TIMEOUT_S", 0.05)
    stores = [_AutoSave(), FakeKVCacheStore(), _AutoSave(), _AutoSave(), _AutoSave()]
    sched, kvc, _ = _tier_scheduler(monkeypatch, stores=stores)
    first, table, meta = _turn_one(sched, kvc)
    _ack_fences(sched, meta)
    assert stores[1]._saving
    output = SchedulerOutput.make_empty()
    output.preempted_req_ids = {"r1"}
    with pytest.raises(RuntimeError, match="did not finish within the drain timeout"):
        sched.build_connector_meta(output)


def test_victim_stores_split_by_class_and_hit_again(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import BLOCK
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _request as request,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import _tokens
    from vllm_torchtpu.offload import victim

    stores = [_AutoSave() for _ in range(5)]
    sched, kvc, _ = _tier_scheduler(monkeypatch, stores=stores, victim_policy=True)
    try:
        first, table, _ = _turn_one(sched, kvc)
        evicted = _victims_of_turn_one(sched, first, table, kvc)
        meta = sched.build_connector_meta(SchedulerOutput.make_empty())
        assert (
            not meta.finished_store_job_ids
            and not sched._raiden_manager.has_pending_work()
        )
        namespace = sched._raiden_manager._key_namespace
        saved = {}
        for name, store in zip(("main", "keys", "gdn-ab", "gdn-c", "ple"), stores):
            for sub_hash in [h for c in store.calls_named("save") for h in c.args[0]]:
                group = int.from_bytes(sub_hash[-8:-4], "big")
                saved[group] = saved.get(group, set()) | {name}
                assert store.entries[sub_hash].device_block_id in evicted.values()
        assert saved == {
            MAIN: {"main"},
            KEYS: {"keys"},
            GDN_A: {"gdn-ab"},
            GDN_B: {"gdn-ab"},
            GDN_C: {"gdn-c"},
            PLE: {"ple"},
        }
        assert sched.telemetry["victim_stores"] == 1
        assert sched.telemetry["victim_store_keys"] == len(evicted)
        line = sched.telemetry_line()
        assert (
            "tier[main] held=3/" in line
            and "tier[ple] held=1/" in line
            and "oldest_age_s=" in line
        )
        second = request("r2", first.prompt_token_ids + _tokens(2000, 1))
        sched.on_new_request(second)
        assert sched.get_num_new_matched_tokens(second, 0) == (3 * BLOCK, True)
        assert namespace == sched._raiden_manager.managers[0]._key_namespace
    finally:
        victim.deactivate()


# -- the model's plan, capacities and registration
# -----------------------------------------


def test_classes_follow_the_models_region_plan(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import tier_group_kind
    from vllm_torchtpu.offload.tier_classes import build_tier_plan, check_served_plan

    _, _, stages, kvc = _served(monkeypatch)
    plan = build_tier_plan(
        stages, kvc.prefix_cacheable_group_ids, tier_group_kind, SERVED_BUDGET, 4.7
    )
    # The design's table, stages 0 to 7.
    assert {c.name: [len(r) for r in c.worker_regions] for c in plan.classes} == {
        "main": [1, 2, 1, 2, 1, 2, 1, 2],
        "keys": [1, 2, 1, 2, 1, 2, 1, 2],
        "gdn-ab": [2, 1, 2, 1, 2, 1, 2, 1],
        "gdn-c": [1, 2, 1, 2, 1, 2, 2, 1],
        "ple": [1, 0, 0, 0, 0, 0, 0, 0],
    }
    assert {c.name: c.groups for c in plan.classes} == {
        "main": (MAIN,),
        "keys": (KEYS,),
        "gdn-ab": (GDN_A, GDN_B),
        "gdn-c": (GDN_C,),
        "ple": (PLE,),
    }
    assert [c.index for c in plan.classes] == [0, 1, 2, 3, 4]
    check_served_plan(plan)
    # A plan that is not the served one is refused.
    partial = build_tier_plan(
        stages, (GDN_A, GDN_B, GDN_C, MAIN, KEYS), tier_group_kind, SERVED_BUDGET, 4.7
    )
    with pytest.raises(ValueError, match="not the served prefill's"):
        check_served_plan(partial)


def test_capacities_at_the_served_geometry(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import tier_group_kind
    from vllm_torchtpu.offload.tier_classes import build_tier_plan

    _, _, stages, kvc = _served(monkeypatch)
    groups = kvc.prefix_cacheable_group_ids
    for key_row, entry_bytes, token_bytes, (m, c) in (
        (
            None,
            {
                "main": 12 * PAGE,
                "keys": 12 * PAGE,
                "gdn-ab": 12 * PAGE,
                "gdn-c": 12 * PAGE,
                "ple": PAGE,
            },
            78_643_200,
            (4765, 1014),
        ),
        (
            KEY_ROW,
            {
                "main": 12 * PAGE,
                "keys": 12 * KEY_ROW,
                "gdn-ab": 12 * PAGE,
                "gdn-c": 12 * PAGE,
                "ple": PAGE,
            },
            44_236_800,
            (7111, 1513),
        ),
    ):
        plan = build_tier_plan(
            stages, groups, tier_group_kind, SERVED_BUDGET, 4.7, key_row_bytes=key_row
        )
        assert {x.name: x.bytes_per_entry for x in plan.classes} == entry_bytes
        checkpoint_bytes = 2 * 12 * PAGE + 12 * PAGE + PAGE
        assert checkpoint_bytes == 121_241_600
        assert (plan.token_blocks, plan.checkpoints) == (m, c)
        assert {x.name: plan.capacity(x) for x in plan.classes} == {
            "main": m,
            "keys": m,
            "gdn-ab": 2 * c,
            "gdn-c": c,
            "ple": c,
        }
        used = sum(plan.capacity(x) * x.bytes_per_entry for x in plan.classes)
        assert used == m * token_bytes + c * checkpoint_bytes
        # what flooring C, then M = int(4.7 C), can leave unused
        assert (
            SERVED_BUDGET - (4.7 * token_bytes + checkpoint_bytes) - token_bytes
            < used
            <= SERVED_BUDGET
        )
    # The ratio is a setting: 6 token-blocks a checkpoint.
    plan = build_tier_plan(
        stages, groups, tier_group_kind, SERVED_BUDGET, 6.0, key_row_bytes=KEY_ROW
    )
    assert plan.token_blocks == int(6.0 * plan.checkpoints)


def _register(stage_config, caches, vllm_config):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    captured = []
    connector = NS(
        _vllm_config=vllm_config,
        connector_worker=NS(kv_cache_config=stage_config, _init_worker=captured.append),
    )
    TPURaidenOffloadingConnector.register_kv_caches(connector, caches)
    return captured


@pytest.mark.parametrize("key_rows", [False, True])
def test_each_stage_registers_its_classes_regions_from_the_plan(monkeypatch, key_rows):
    from unittest.mock import patch

    from vllm.distributed import parallel_state

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _stage_caches,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import (
        _fake_tpu_sync,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import pool_regions
    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

    cfg, _, stages, kvc = _served(monkeypatch, key_rows=key_rows)
    _spec(monkeypatch, cfg, stages, kvc)  # records the per-worker configs
    nb = stages[0].num_blocks
    shape = (nb, 3200, 1, 4, 256)
    seen_ple = []
    for rank, stage in enumerate(stages):
        spec = raiden_store.TPURaidenStoreOffloadingSpec(
            _spec_config(kvc, stages), _vllm_config(cfg), stage
        )
        plan = spec.tier_plan
        regions = [
            torch.zeros(shape, dtype=torch.float8_e4m3fn)
            for _ in range(pool_regions(stage))
        ]
        caches, index = _stage_caches(stage, regions)
        (canonical,) = _register(stage, caches, spec.vllm_config)
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
            get_offloading_group_ids,
        )

        # each offloaded group refers to the regions its own layers occupy
        offload_gids = get_offloading_group_ids(stage)
        assert len(canonical.group_data_refs) == len(offload_gids)
        for off_idx, gid in enumerate(offload_gids):
            group = stage.kv_cache_groups[gid]
            assert sorted(
                r.tensor_idx for r in canonical.group_data_refs[off_idx]
            ) == sorted({index[n] for n in group.layer_names})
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
        assert {c.name for c in plan.classes if c.worker_regions[rank]} == set(
            worker.workers
        )
        by_port = {
            kw["raiden_controller_address"]: (tensors, kw) for tensors, kw in registered
        }
        base_port = raiden_store._DEFAULT_CONTROLLER_PORT
        for c in plan.classes:
            address = f"127.0.0.1:{base_port + c.index}"
            if not c.worker_regions[rank]:
                assert address not in by_port
                continue
            tensors, kw = by_port[address]
            assert kw["host_blocks_to_allocate"] == plan.capacity(c)
            ptrs = [t[0].untyped_storage().data_ptr() for t in tensors]
            assert ptrs == [
                regions[r].untyped_storage().data_ptr() for r in c.worker_regions[rank]
            ]
            for (t,) in tensors:
                if c.name == "keys" and key_rows:
                    # 8 rows of the keys' leading 409,600 bytes a page, over the whole
                    # storage at offset 0
                    assert t.shape == (nb * 8, KEY_ROW) and t.storage_offset() == 0
                else:
                    assert t.shape == shape
            if c.name == "ple":
                seen_ple.append(rank)
        worker.shutdown()
    assert seen_ple == [0]


def _spec_config(kvc, stages):
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _pp8_offloading_config,
    )

    return _pp8_offloading_config(kvc, stages, SERVED_BUDGET)


def test_registration_refuses_tensors_that_do_not_follow_the_plan(monkeypatch):
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _stage_caches,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import pool_regions

    cfg, _, stages, kvc = _served(monkeypatch)
    _spec(monkeypatch, cfg, stages, kvc)
    stage = next(s for s in stages if pool_regions(s) == 2)
    shape = (4, 3200, 1, 4, 256)
    regions = [torch.zeros(shape, dtype=torch.float8_e4m3fn) for _ in range(2)]
    vllm_config = _vllm_config(cfg)
    # Two regions collapsed into one storage.
    collapsed, _ = _stage_caches(stage, [regions[0], regions[0]])
    with pytest.raises(
        AssertionError, match="planned in pool region|share one storage"
    ):
        _register(stage, collapsed, vllm_config)
    # One layer given the other region's storage.
    caches, index = _stage_caches(stage, regions)
    name = next(n for n, r in index.items() if r == 1)
    caches[name] = [regions[0]] if isinstance(caches[name], list) else regions[0]
    with pytest.raises(AssertionError, match="planned in pool region"):
        _register(stage, caches, vllm_config)


# -- scope and the flag off ---------------------------------------------------------


@pytest.mark.parametrize(
    "extra, env, error",
    [
        (
            {
                "global_registry_address": "registry:50051",
                "store_server_ip": "10.0.0.1",
            },
            {},
            "global registry",
        ),
        ({"kv_pool_group": "pool-a"}, {}, "peer store group"),
        (
            {
                "raiden_storage_path": "STORAGE",
                "experimental_raiden_storage_skip_parallelism_check": True,
            },
            {"PYTHONHASHSEED": "0"},
            "storage tier",
        ),
        ({}, {"RAIDEN_SHM_KEY": "segment"}, "RAIDEN_SHM_KEY is not supported"),
    ],
)
def test_the_flag_is_refused_outside_the_local_dram_tier(
    monkeypatch, tmp_path, extra, env, error
):
    cfg, _, stages, kvc = _served(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    extra = {k: (str(tmp_path) if v == "STORAGE" else v) for k, v in extra.items()}
    with pytest.raises(ValueError, match=error):
        _spec(monkeypatch, cfg, stages, kvc, **extra)


@pytest.mark.parametrize(
    "flag", ["VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", "VLLM_TPU_OFFLOAD_TIER_CHECK"]
)
def test_key_rows_and_check_need_the_classes(monkeypatch, flag):
    cfg, _, stages, kvc = _served(monkeypatch, classes=False)
    monkeypatch.setenv(flag, "1")
    with pytest.raises(ValueError, match="need VLLM_TPU_OFFLOAD_TIER_CLASSES=1"):
        _spec(monkeypatch, cfg, stages, kvc)


@pytest.mark.parametrize("value", [None, "0"])
def test_flag_off_builds_the_single_store_as_before(monkeypatch, value):
    from unittest.mock import MagicMock

    from vllm_torchtpu.offload import raiden_store

    cfg, _, stages, kvc = _served(monkeypatch, classes=False)
    if value is not None:
        monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_CLASSES", value)
    spec = _spec(monkeypatch, cfg, stages, kvc)
    assert spec.tier_plan is None
    built = MagicMock()
    monkeypatch.setattr(raiden_store, "RaidenOffloadingManager", built)
    spec.get_manager()
    (call,) = built.call_args_list
    assert set(call.kwargs) == {
        "kernel_physical_blocks_capacity",
        "offload_logical_blocks_capacity",
        "device_block_size_factor",
        "world_size",
        "dp_rank",
        "raiden_controller_port",
        "raiden_job_name",
        "global_registry_address",
        "store_server_ip",
        "kv_pool_group",
        "key_namespace",
        "secondary_backend_configs",
        "slru_probation_frac",
    }
    assert (
        call.kwargs["raiden_controller_port"] == raiden_store._DEFAULT_CONTROLLER_PORT
        and call.kwargs["world_size"] == 8
    )
    assert call.kwargs["offload_logical_blocks_capacity"] == SERVED_BUDGET // (
        16 * PAGE
    )


def _flag_off_call_log(monkeypatch):
    """The fake store's calls for write-through and victim traffic, flag off."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import BLOCK
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _request as request,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import (
        _Blocks,
        _tokens,
    )
    from vllm_torchtpu.offload import victim

    store = FakeKVCacheStore()
    sched, kvc, _ = _tier_scheduler(monkeypatch, single_store=store)
    first, table, meta = _turn_one(sched, kvc)
    _ack_fences(sched, meta)
    store.complete_save([h for c in store.calls_named("save") for h in c.args[0]])
    sched.build_connector_meta(SchedulerOutput.make_empty())
    second = request("r2", first.prompt_token_ids + _tokens(2000, 1))
    sched.on_new_request(second)
    sched.get_num_new_matched_tokens(second, 0)
    blocks = _Blocks()
    blocks.next_id = 100
    alloc = []
    for group in kvc.kv_cache_groups:
        if isinstance(group.kv_cache_spec, CircularBufferSpec):
            ids = blocks.take(1)
        elif isinstance(group.kv_cache_spec, MambaSpec):
            ids = [0, 0, *blocks.take(1)]
        else:
            ids = blocks.take(3)
        alloc.append([KVCacheBlock(i, is_null=i == 0) for i in ids])
    sched.update_state_after_alloc(second, KVCacheBlocks(tuple(alloc)), 3 * BLOCK)
    sched.build_connector_meta(SchedulerOutput.make_empty())
    (load,) = store.calls_named("load")
    store.complete_load(load.args[0])
    sched.build_connector_meta(SchedulerOutput.make_empty())

    # the victim path on a fresh scheduler
    victim_store = _AutoSave()
    vsched, vkvc, _ = _tier_scheduler(
        monkeypatch, victim_policy=True, single_store=victim_store
    )
    try:
        vfirst, vtable, _ = _turn_one(vsched, vkvc)
        _victims_of_turn_one(vsched, vfirst, vtable, vkvc)
        vsched.build_connector_meta(SchedulerOutput.make_empty())
    finally:
        victim.deactivate()

    def shown(value):
        if isinstance(value, bytes):
            return value.hex()
        if isinstance(value, (list, tuple)):
            return [shown(v) for v in value]
        if hasattr(value, "device_block_id"):
            return (
                "slice",
                value.device_block_id,
                getattr(value.status, "name", value.status),
            )
        if callable(value) or value is None:
            return None
        return value

    return [
        (c.name, shown(list(c.args))) for s in (store, victim_store) for c in s.calls
    ]


# Golden digest of the flag-off single-store call log (insert/save/lookup/load
# plus eviction callback registration) on the served PP8 geometry.
FLAG_OFF_CALLS_SHA256 = (
    "4d1e81953956b811c392700ea6f363f6b05d7cd8fd58b88a624df0976a36923b"
)


def test_flag_off_issues_the_same_store_and_load_calls(monkeypatch):
    calls = _flag_off_call_log(monkeypatch)
    assert {name for name, _ in calls} >= {"insert", "save", "lookup", "load"}
    digest = hashlib.sha256(repr(calls).encode()).hexdigest()
    assert digest == FLAG_OFF_CALLS_SHA256, digest


def test_lookup_line_shows_each_class_and_restore_line_counts_class_bytes(monkeypatch):
    import json
    from unittest.mock import patch

    from vllm.v1.core.sched.output import SchedulerOutput

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _request as request,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import _tokens
    from vllm_torchtpu.offload import lookup_log

    monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    sched, kvc, stores = _tier_scheduler(monkeypatch)
    first, table, meta = _turn_one(sched, kvc, boundaries=(2, 3))
    _ack_fences(sched, meta)
    for store in stores:
        store.complete_save([h for c in store.calls_named("save") for h in c.args[0]])
    sched.build_connector_meta(SchedulerOutput.make_empty())
    namespace = sched._raiden_manager._key_namespace
    del stores[1].entries[_sub_of(first.block_hashes[2], KEYS, namespace)]
    del stores[3].entries[_sub_of(first.block_hashes[1], GDN_C, namespace)]
    lines = []
    with patch.object(
        lookup_log.logger, "info", side_effect=lambda fmt, *a: lines.append(fmt % a)
    ):
        second = request("r2", first.prompt_token_ids + _tokens(300, 2))
        sched.on_new_request(second)
        sched.get_num_new_matched_tokens(second, 0)
    (line,) = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("prefix-lookup ")
    ]
    assert line["tier_class"] == {
        "main": 3,
        "keys": 2,
        "gdn-ab": [2, 3],
        "gdn-c": [3],
        "ple": [2, 3],
    }
    assert line["tier_attn"] == 2

    # tier-restore: a job's bytes are its keys at their classes' entry sizes
    tier = sched._raiden_manager
    log = lookup_log.RestoreLog(tier, tier.bytes_of_keys)
    keys = [
        make_offload_key(bytes(first.block_hashes[0]), g) for g in (MAIN, KEYS, PLE)
    ]
    sizes = {c.name: c.bytes_per_entry for c in tier.classes}
    assert sizes["main"] == 12 * PAGE and sizes["ple"] == PAGE
    tier.submit_load_job(99, keys, [1, 2, 3], "r9", pinned=False)
    assert log.jobs[99][2] == sizes["main"] + sizes["keys"] + sizes["ple"]


def test_a_raiden_that_refuses_the_key_row_view_stops_registering(monkeypatch):
    from unittest.mock import patch

    from vllm.distributed import parallel_state

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _stage_caches,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import pool_regions
    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

    cfg, _, stages, kvc = _served(monkeypatch, key_rows=True)
    _spec(monkeypatch, cfg, stages, kvc)
    stage = stages[1]
    spec = raiden_store.TPURaidenStoreOffloadingSpec(
        _spec_config(kvc, stages), _vllm_config(cfg), stage
    )
    shape = (stage.num_blocks, 3200, 1, 4, 256)
    regions = [
        torch.zeros(shape, dtype=torch.float8_e4m3fn)
        for _ in range(pool_regions(stage))
    ]
    caches, _ = _stage_caches(stage, regions)
    (canonical,) = _register(stage, caches, spec.vllm_config)
    attempts = []

    class KVCacheManager:
        def __init__(self, *, kv_caches, **kwargs):
            attempts.append(kwargs["raiden_controller_address"])
            if kv_caches[0][0].shape[0] != shape[0]:
                raise ValueError(
                    "Tensor's leading (block) dimension does not match its base "
                    "storage buffer"
                )

    import sys
    import types

    api = types.ModuleType("tpu_sync.api.torch")
    api.kv_cache_manager = types.SimpleNamespace(KVCacheManager=KVCacheManager)
    modules = {
        "tpu_sync": types.ModuleType("tpu_sync"),
        "tpu_sync.api": types.ModuleType("tpu_sync.api"),
        "tpu_sync.api.torch": api,
        "tpu_sync.api.torch.kv_cache_manager": api.kv_cache_manager,
    }
    with (
        patch.dict(sys.modules, modules),
        patch.object(
            RaidenStoreOffloadingWorker, "_controller_reachable", return_value=True
        ),
        patch.object(
            parallel_state, "get_world_group", return_value=NS(rank_in_group=1)
        ),
    ):
        worker = spec.get_worker(canonical)
        for class_worker in worker.workers.values():
            class_worker._register_thread.join(timeout=10)
    keys_address = f"127.0.0.1:{raiden_store._DEFAULT_CONTROLLER_PORT + 1}"
    # one attempt for the refused view, no retry; the other classes registered
    assert attempts.count(keys_address) == 1
    assert not worker.workers["keys"]._register_thread.is_alive()
    assert worker.workers["keys"]._mgr is None
    assert all(w._mgr is not None for n, w in worker.workers.items() if n != "keys")
    worker.shutdown()


def _check_world(monkeypatch, rank):
    """A stage's caches registered with check mode on, rows read on the CPU."""
    from unittest.mock import patch

    from vllm.distributed import parallel_state

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _stage_caches,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.offload import pool_regions
    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    cfg, _, stages, kvc = _served(monkeypatch)
    _spec(monkeypatch, cfg, stages, kvc)
    stage = stages[rank]
    spec = raiden_store.TPURaidenStoreOffloadingSpec(
        _spec_config(kvc, stages), _vllm_config(cfg), stage
    )
    gen = torch.Generator().manual_seed(rank)
    shape = (stage.num_blocks, 3200, 1, 4, 256)
    regions = [
        torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen).view(
            torch.float8_e4m3fn
        )
        for _ in range(pool_regions(stage))
    ]
    caches, _ = _stage_caches(stage, regions)
    connector = NS(
        _vllm_config=spec.vllm_config,
        connector_worker=NS(
            kv_cache_config=stage, _init_worker=lambda c: None, spec=spec
        ),
    )
    with patch.object(
        parallel_state, "get_world_group", return_value=NS(rank_in_group=rank)
    ):
        TPURaidenOffloadingConnector.register_kv_caches(connector, caches)
    return connector, regions, spec.tier_plan


def test_check_mode_counts_a_load_that_returns_other_bytes(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput

    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import BLOCK
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_host_tier import (
        _request as request,
    )
    from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_offload import (
        _Blocks,
        _tokens,
    )
    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingWorkerMetadata,
        TPURaidenOffloadingConnector,
    )

    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_CHECK", "1")
    sched, kvc, stores = _tier_scheduler(monkeypatch)
    first, table, meta = _turn_one(sched, kvc)
    assert not meta.tier_check_stores  # nothing saved yet
    _ack_fences(sched, meta)
    for store in stores:
        store.complete_save([h for c in store.calls_named("save") for h in c.args[0]])
    saved = sched.build_connector_meta(SchedulerOutput.make_empty())
    # every saved entry with its class and source block
    source = {}
    for gid in kvc.prefix_cacheable_group_ids:
        if isinstance(kvc.kv_cache_groups[gid].kv_cache_spec, MambaSpec):
            source[bytes(make_offload_key(bytes(first.block_hashes[2]), gid))] = table[
                gid
            ][2]
        else:
            for c in range(3):
                key = make_offload_key(bytes(first.block_hashes[c]), gid)
                source[bytes(key)] = table[gid][c]
    assert {k: b for _, k, b in saved.tier_check_stores} == source
    names = {k: n for n, k, _ in saved.tier_check_stores}
    assert names[bytes(make_offload_key(bytes(first.block_hashes[0]), KEYS))] == "keys"

    second = request("r2", first.prompt_token_ids + _tokens(2000, 1))
    sched.on_new_request(second)
    assert sched.get_num_new_matched_tokens(second, 0) == (3 * BLOCK, True)
    blocks = _Blocks()
    blocks.next_id = 30
    alloc = []
    for group in kvc.kv_cache_groups:
        if isinstance(group.kv_cache_spec, CircularBufferSpec):
            ids = blocks.take(1)
        elif isinstance(group.kv_cache_spec, MambaSpec):
            ids = [0, 0, *blocks.take(1)]
        else:
            ids = blocks.take(3)
        alloc.append([KVCacheBlock(i, is_null=i == 0) for i in ids])
    sched.update_state_after_alloc(second, KVCacheBlocks(tuple(alloc)), 3 * BLOCK)
    sched.build_connector_meta(SchedulerOutput.make_empty())
    for store in stores:
        for call in store.calls_named("load"):
            store.complete_load(call.args[0])
    landed = sched.build_connector_meta(SchedulerOutput.make_empty())
    assert len(landed.tier_check_loads) == len(source)

    # Stage 1's worker hashes what was saved, the bytes land (one load gets
    # other bytes), and it compares.
    rank = 1
    connector, regions, plan = _check_world(monkeypatch, rank)
    check = connector._tier_check
    check._read = _cpu_rows
    connector._get_connector_metadata = lambda: saved
    TPURaidenOffloadingConnector._run_tier_check(connector)
    by_name = {c.name: c for c in plan.classes}
    wrong = None
    for name, key, dst in landed.tier_check_loads:
        own = by_name[name].worker_regions[rank]
        for r in own:
            regions[r].view(torch.uint8)[dst].copy_(
                regions[r].view(torch.uint8)[source[key]]
            )
        if wrong is None and name == "gdn-c" and own:
            wrong = (own[0], dst)
    regions[wrong[0]].view(torch.uint8)[wrong[1], 7] ^= (
        1  # a load that returns other bytes
    )
    connector._get_connector_metadata = lambda: landed
    TPURaidenOffloadingConnector._run_tier_check(connector)
    counts = check.take_counts()
    assert counts["gdn-c"][:3] == [1, 1, 0]
    assert all(v[1] == 0 for n, v in counts.items() if n != "gdn-c")
    assert counts["main"][0] == 3  # one comparison a key, over the class's regions
    assert "ple" not in counts  # stage 1 has no PLE region

    # The counts reach the scheduler's telemetry line.
    report = RaidenOffloadingWorkerMetadata(completed_jobs={}, tier_check=counts)
    merged = report.aggregate(
        RaidenOffloadingWorkerMetadata(completed_jobs={}, tier_check=counts)
    )
    assert merged.tier_check["gdn-c"][:2] == [2, 2]
    sched.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=merged))
    line = sched.telemetry_line()
    assert "tier_check[gdn-c] compared=2 mismatched=2 missing=0 errors=0" in line


def test_check_mode_off_issues_no_checksum(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.offload import tier_check

    monkeypatch.delenv("VLLM_TPU_OFFLOAD_TIER_CHECK", raising=False)
    built = []
    monkeypatch.setattr(
        tier_check.TierCheck, "__init__", lambda *a, **k: built.append(a)
    )
    sched, kvc, stores = _tier_scheduler(monkeypatch)
    first, table, meta = _turn_one(sched, kvc)
    _ack_fences(sched, meta)
    for store in stores:
        store.complete_save([h for c in store.calls_named("save") for h in c.args[0]])
    done = sched.build_connector_meta(SchedulerOutput.make_empty())
    assert done.tier_check_stores == [] and done.tier_check_loads == []
    assert "tier_check[" not in sched.telemetry_line()
    connector, _, _ = _check_world(monkeypatch, 0)
    assert "_tier_check" not in vars(connector) and not built


def test_class_ports_stay_out_of_the_ephemeral_range(monkeypatch):
    from vllm_torchtpu.offload import raiden_store

    cfg, _, stages, kvc = _served(monkeypatch)
    monkeypatch.setattr(raiden_store, "ephemeral_port_range", lambda: (32768, 60999))
    spec = _spec(monkeypatch, cfg, stages, kvc)
    base = raiden_store._DEFAULT_CONTROLLER_PORT
    assert [spec.tier_controller_port(c) for c in spec.tier_plan.classes] == list(
        range(base, base + 5)
    )
    # A base inside the range is refused: a port-0 listener could hold it.
    with pytest.raises(ValueError, match="ephemeral range 32768-60999"):
        _spec(monkeypatch, cfg, stages, kvc, raiden_controller_port=51515)


def test_single_store_port_stays_out_of_the_ephemeral_range(monkeypatch):
    from vllm_torchtpu.offload import raiden_store

    cfg, _, stages, kvc = _served(monkeypatch, classes=False)
    monkeypatch.setattr(raiden_store, "ephemeral_port_range", lambda: (32768, 60999))
    from unittest.mock import MagicMock

    monkeypatch.setattr(raiden_store, "RaidenOffloadingManager", MagicMock())
    spec = _spec(monkeypatch, cfg, stages, kvc)
    # The store binds this port and every worker dials it: one value.
    assert spec.tier_plan is None
    assert spec.raiden_controller_port == raiden_store._DEFAULT_CONTROLLER_PORT
    spec.get_manager()
    _spec(monkeypatch, cfg, stages, kvc, raiden_controller_port=31515).get_manager()
    inside = _spec(monkeypatch, cfg, stages, kvc, raiden_controller_port=51515)
    with pytest.raises(ValueError, match=r"controller ports \[51515\]"):
        inside.get_manager()
    with pytest.raises(ValueError, match=r"controller ports \[51515\]"):
        inside.get_worker(None)


def test_check_reads_rows_byte_for_byte_through_the_dma_gather():
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.offload import tier_check

    gen = np.random.default_rng(0)
    region = gen.integers(
        0, 256, (4, 8, 1, 4, 256), dtype=np.uint8
    )  # 4 pages of 8 rows
    read = tier_check.read_rows_fn(interpret=True)
    pool = jnp.asarray(region).view(jnp.float8_e4m3fn)
    idx = jnp.arange(16, 18, dtype=jnp.int32)  # page 2, its first two rows
    got = np.asarray(read(pool, idx))
    assert got.dtype == np.uint8 and got.shape == (2, 4, 256)
    assert np.array_equal(got, region.reshape(-1, 4, 256)[16:18])  # NaN bytes included


def test_check_read_op_builds():
    pytest.importorskip("torch_tpu._internal.pallas")
    from vllm_torchtpu.offload import tier_check

    op = tier_check.read_rows_op()
    assert callable(op)


@pytest.mark.parametrize("classes", [True, False])
def test_flushed_stores_drain_before_same_step_loads_with_the_classes(
    monkeypatch, classes
):
    """With the classes, a launched store whose source block this step reallocates
    finishes before any load (possibly into that block) is submitted. Flag off keeps
    today's order: loads first, then the flush drain."""
    from unittest.mock import patch

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_store import (
        AdmissionOp,
        FinishedJob,
        RaidenLoadStoreSpec,
    )

    if classes:
        sched, kvc, _ = _tier_scheduler(monkeypatch)
    else:
        sched, kvc, _ = _tier_scheduler(monkeypatch, single_store=FakeKVCacheStore())
    manager = sched._raiden_manager
    order = []
    key = make_offload_key(b"hash_0001", MAIN)
    crafted = OffloadingConnectorMetadata(
        load_jobs={
            7: TransferJob(
                req_id="r2",
                src_spec=RaidenLoadStoreSpec([key]),
                dst_spec=GPULoadStoreSpec([12], group_sizes=[1], block_indices=[0]),
            )
        },
        store_jobs={},
        jobs_to_flush={5},
    )
    with (
        patch.object(
            OffloadingConnectorScheduler, "build_connector_meta", return_value=crafted
        ),
        patch.object(manager, "is_job_launched", side_effect=lambda j: j == 5),
        patch.object(
            manager,
            "drain_jobs",
            side_effect=lambda ids: order.append(("drain", sorted(ids)))
            or [FinishedJob(5, AdmissionOp.STORE, True)],
        ),
        patch.object(
            manager,
            "submit_load_job",
            side_effect=lambda *a, **k: order.append(("load", a[0])),
        ),
        patch.object(manager, "poll_finished_jobs", return_value=[]),
    ):
        meta = sched.build_connector_meta(SchedulerOutput.make_empty())
    expected = (
        [("drain", [5]), ("load", 7)] if classes else [("load", 7), ("drain", [5])]
    )
    assert order == expected
    assert meta.finished_store_job_ids == [5]
