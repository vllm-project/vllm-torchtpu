# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Fix E (producer_draft_cache) and FIX-H load-failure diversion."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.core import producer_draft_cache as pdc
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    FinishedJob,
    RaidenLoadStoreSpec,
)
from vllm_torchtpu.offload.tier_classes import (
    SERVED_CLASSES,
    SERVED_CLASSES_DRAFT_CACHE,
    TierClass,
    TieredOffloadingManager,
    check_served_plan,
)


def _spec(prefix_cacheable: bool = True, bucket: str | None = None):
    ns = SimpleNamespace(prefix_cacheable=prefix_cacheable)
    if bucket is not None:
        ns.q38_kv_bucket = bucket
    return ns


def _group(spec, layer_names: list[str]):
    return SimpleNamespace(kv_cache_spec=spec, layer_names=layer_names)


def test_enabled_env_validation(monkeypatch):
    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_KV", raising=False)
    assert not pdc._enabled()

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "0")
    assert not pdc._enabled()

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "2")
    with pytest.raises(ValueError, match="must be unset, 0 or 1"):
        pdc._enabled()

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    with pytest.raises(ValueError, match="QWEN4_EXP_PD_DRAFT_KV=1"):
        pdc._enabled()

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    assert pdc._enabled()


def test_draft_group_ids_and_producer_config_pp_projection():
    target = _group(_spec(True), ["model.layers.0.attn"])
    draft_main = _group(_spec(True, pdc._BUCKET), ["mtp.layers.0.attn"])
    # PP worker 0 projection: empty layer_names, spec keeps the F2 draft bucket.
    draft_keys_pp0 = _group(_spec(True, pdc._BUCKET), [])
    draft_ring = _group(_spec(False, pdc._BUCKET), ["mtp.layers.0.ring"])
    cfg = SimpleNamespace(
        kv_cache_groups=[target, draft_main, draft_keys_pp0, draft_ring]
    )

    assert pdc.draft_group_ids(cfg) == (1, 2)
    assert pdc.producer_config(cfg) is True

    decode_cfg = SimpleNamespace(kv_cache_groups=[target])
    assert pdc.draft_group_ids(decode_cfg) == ()
    assert pdc.producer_config(decode_cfg) is False


def test_check_served_plan_draft_cache_table(monkeypatch):
    def _make_plan(table: dict[str, tuple[int, int]]) -> SimpleNamespace:
        classes = []
        for idx, (name, (n_regions, n_workers)) in enumerate(table.items()):
            # Distribute n_regions across n_workers to match counts.
            per_w = [tuple(range(1)) for _ in range(n_workers)]
            extra = n_regions - n_workers
            if extra > 0:
                per_w[0] = tuple(range(1 + extra))
            classes.append(
                TierClass(
                    name=name,
                    index=idx,
                    kind=name.split("-")[0],
                    groups=(idx,),
                    worker_regions=tuple(per_w),
                    row_bytes=64,
                )
            )
        return SimpleNamespace(classes=tuple(classes))

    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    check_served_plan(_make_plan(SERVED_CLASSES))
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_CLASSES"):
        check_served_plan(_make_plan(SERVED_CLASSES_DRAFT_CACHE))

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    check_served_plan(_make_plan(SERVED_CLASSES_DRAFT_CACHE))
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_CLASSES"):
        check_served_plan(_make_plan(SERVED_CLASSES))


def test_fixh_inflight_cut_stops_at_first_loading_key():
    tel = {"inflight_cuts": 0}
    sched = SimpleNamespace(_chunks_being_loaded={"k2"})
    assert pdc._inflight_cut(sched, ["k0", "k1", "k2", "k3"], 4, tel) == 2
    assert tel["inflight_cuts"] == 1
    assert pdc._inflight_cut(sched, ["k0", "k1"], 2, tel) == 2
    assert tel["inflight_cuts"] == 1


def test_fixh_divert_draft_only_load_failure_and_report_target_failure():
    class _FakeManager(TieredOffloadingManager):
        def __init__(self, failed_groups: dict[int, frozenset[int]]):
            self._failed_groups = dict(failed_groups)

        def take_failed_load_groups(self, job_id: int) -> frozenset[int] | None:
            return self._failed_groups.pop(job_id, None)

    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(
        kv_group_configs=[
            SimpleNamespace(group_idx=0),
            SimpleNamespace(group_idx=1),
            SimpleNamespace(group_idx=2),
        ]
    )
    sched.__dict__[pdc._TIER] = (2,)
    sched.__dict__[pdc._TIER_TEL] = {"fail_drops": 0}
    sched.__dict__["_q38_draft_failure_hook"] = pdc.divert_draft_load_failure
    sched.__dict__["_raiden_manager"] = _FakeManager(
        {
            10: frozenset({2}),  # draft-only failure -> diverted
            11: frozenset({0, 2}),  # includes target group 0 -> reported
        }
    )

    req_draft = SimpleNamespace(
        request_id="req-draft",
        _q38_producer_draft_hit=256,
        _q38_draft_tier=(64, 256),
    )
    req_target = SimpleNamespace(
        request_id="req-target",
        _q38_producer_draft_hit=256,
        _q38_draft_tier=(64, 256),
    )
    sched.__dict__[pdc._DRAFT_JOBS] = {
        10: (req_draft, 64, 256),
        11: (req_target, 64, 256),
    }

    job_draft_only = FinishedJob(
        job_id=10,
        op=AdmissionOp.LOAD,
        success=False,
        req_id="req-draft",
        failed_device_block_ids=[1, 2],
    )
    assert sched._q38_is_failed_load(job_draft_only) is False
    assert getattr(req_draft, pdc.REQUEST_ATTR) == 64
    assert getattr(req_draft, pdc.CAP_ATTR) == 64
    assert getattr(req_draft, pdc.TIER_ATTR) == (64, 64)
    assert sched.__dict__["_q38_fixh_tel"]["draft_only_failures"] == 1

    job_target = FinishedJob(
        job_id=11,
        op=AdmissionOp.LOAD,
        success=False,
        req_id="req-target",
        failed_device_block_ids=[3, 4],
    )
    assert sched._q38_is_failed_load(job_target) is True
    assert getattr(req_target, pdc.REQUEST_ATTR) == 256
    assert sched.__dict__["_q38_fixh_tel"]["failed_load_jobs"] == 1


def test_first_allocation_hole_tier_window_stale_and_clip():
    single_target = SimpleNamespace(block_size=16)
    cached_tokens: list[int] = []
    single_draft = SimpleNamespace(
        block_size=16,
        cache_blocks=lambda req, n, *a, **kw: cached_tokens.append(n),
    )
    state = pdc._State(gids=(1,), spec_groups=[])
    pdc._clip_cache_blocks(single_draft, state.limits)
    manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[single_target, single_draft]),
        create_kv_cache_blocks=lambda blocks: SimpleNamespace(blocks=blocks),
    )

    # Hole (Dp=16 < Hp=48) with no external tokens -> clips cache_blocks to 16.
    req = SimpleNamespace(request_id="r1", num_preemptions=0)
    computed = SimpleNamespace(blocks=([0, 1, 2], [10]))
    out = pdc._first_allocation(manager, state, req, 48, computed, 0)
    assert len(out.blocks[1]) == 1
    assert getattr(req, pdc.REQUEST_ATTR) == 16
    assert state.limits["r1"] == 16
    single_draft.cache_blocks(req, 64)
    assert cached_tokens[-1] == 16

    # Matching tier window extends Dp from 16 to 32 (capped at Hp=48).
    req2 = SimpleNamespace(request_id="r2", num_preemptions=0, _q38_draft_tier=(16, 32))
    pdc._first_allocation(
        manager, state, req2, 16, SimpleNamespace(blocks=([0], [10])), 32
    )
    assert getattr(req2, pdc.REQUEST_ATTR) == 32
    assert getattr(req2, pdc.TIER_ATTR) == (16, 32)
    assert state.limits["r2"] == 32

    # Stale tier window (tier[0]=0 != local dp=16) is ignored.
    req3 = SimpleNamespace(request_id="r3", num_preemptions=0, _q38_draft_tier=(0, 48))
    pdc._first_allocation(
        manager, state, req3, 16, SimpleNamespace(blocks=([0], [10])), 32
    )
    assert getattr(req3, pdc.REQUEST_ATTR) == 16
    assert getattr(req3, pdc.TIER_ATTR) == (16, 16)

    # CAP_ATTR clips even below state.limits.
    setattr(req2, pdc.CAP_ATTR, 8)
    single_draft.cache_blocks(req2, 32)
    assert cached_tokens[-1] == 8


def test_prepare_load_e_merges_spec_fields_and_handles_draft_pin_drop():
    class _StubManager:
        def __init__(self, draft_pinned: bool):
            self._draft_pinned = draft_pinned

        def prepare_load(self, keys, ctx):
            if "d0" in keys:
                if not self._draft_pinned:
                    return RaidenLoadStoreSpec(keys, pinned=False)
                return RaidenLoadStoreSpec(
                    keys,
                    key_sources={"d0": ("host", 1)},
                )
            return RaidenLoadStoreSpec(
                keys,
                key_sources={"t0": ("host", 1), "t1": ("remote", 1)},
            )

    req_status = SimpleNamespace(req_context=SimpleNamespace(req_id="r1"))

    # Both pinned: merges key_sources in order.
    sched_ok = SimpleNamespace(
        manager=_StubManager(draft_pinned=True),
        __dict__={pdc._TIER_TEL: {"pin_drops": 0}},
    )
    req_ok = SimpleNamespace(request_id="r1", _q38_producer_draft_hit=64)
    group_sizes, block_indices = [2, 1], [0, 0]
    spec, keys, dst = pdc._prepare_load_e(
        sched_ok,
        req_ok,
        req_status,
        ["t0", "d0", "t1"],
        [1, 2, 3],
        group_sizes,
        block_indices,
        draft_key_pos=[1],
        draft_block_pos=[1],
        draft_group_pos=[(1, 4)],
        d_start=32,
        d_end=64,
    )
    assert spec.pinned is True
    assert keys == ["t0", "d0", "t1"]
    assert dst == [1, 2, 3]
    assert spec.key_sources == {
        "t0": ("host", 1),
        "t1": ("remote", 1),
        "d0": ("host", 1),
    }

    # Draft pin drop: keeps target_spec (with key_sources),
    # drops draft keys/blocks, zeroes draft group size, lowers Dp.
    sched_drop = SimpleNamespace(
        manager=_StubManager(draft_pinned=False),
        __dict__={pdc._TIER_TEL: {"pin_drops": 0}},
    )
    req_drop = SimpleNamespace(request_id="r1", _q38_producer_draft_hit=64)
    group_sizes, block_indices = [2, 1], [0, 0]
    spec2, keys2, dst2 = pdc._prepare_load_e(
        sched_drop,
        req_drop,
        req_status,
        ["t0", "d0", "t1"],
        [1, 2, 3],
        group_sizes,
        block_indices,
        draft_key_pos=[1],
        draft_block_pos=[1],
        draft_group_pos=[(1, 4)],
        d_start=32,
        d_end=64,
    )
    assert spec2.pinned is True
    assert keys2 == ["t0", "t1"]
    assert dst2 == [1, 3]
    assert group_sizes == [2, 0]
    assert block_indices == [0, 4]
    assert spec2.key_sources == {"t0": ("host", 1), "t1": ("remote", 1)}
    assert getattr(req_drop, pdc.REQUEST_ATTR) == 32
    assert getattr(req_drop, pdc.CAP_ATTR) == 32


def test_install_tier_refuses_staged_and_non_victim():
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            _group(_spec(True), ["model.layers.0.attn"]),
            _group(_spec(True, pdc._BUCKET), ["mtp.layers.0.attn"]),
        ]
    )
    group_cfgs = [
        SimpleNamespace(
            group_idx=0, sliding_window_size_in_chunks=None, is_eagle_group=False
        ),
        SimpleNamespace(
            group_idx=1, sliding_window_size_in_chunks=None, is_eagle_group=False
        ),
    ]
    sched = SimpleNamespace(
        config=SimpleNamespace(
            kv_group_configs=group_cfgs, supports_partial_tail=False
        ),
        _lookup_groups=(0, 1),
        _victim=False,
        _staged=object(),
    )
    with pytest.raises(ValueError, match="staged offload is enabled"):
        pdc._install_tier(sched, kv_cfg)


def test_inflight_draft_chunks_do_not_delay_target_lookup(monkeypatch):
    """In-flight draft keys in _chunks_being_loaded must not defer super()._lookup(),
    while remaining visible to draft_tier_lookup() / _inflight_cut()."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    pdc.patch_draft_tier()

    def fake_super_lookup(self, req_status, *args, **kwargs):
        # Mirror vLLM _lookup_complete_chunks checking all groups against
        # _chunks_being_loaded.
        loading = self._chunks_being_loaded or set()
        for gs in req_status.group_states:
            if any(k in loading for k in gs.offload_keys):
                return None
        return 64

    monkeypatch.setattr(OffloadingConnectorScheduler, "_lookup", fake_super_lookup)

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched.__dict__[pdc._TIER] = (1,)
    sched.__dict__[pdc._TIER_TEL] = {
        "lookups": 0,
        "deferred": 0,
        "windows": 0,
        "window_tokens": 0,
        "inflight_cuts": 0,
    }
    sched.config = SimpleNamespace(
        kv_group_configs=[
            SimpleNamespace(group_idx=0, tokens_per_chunk=32),
            SimpleNamespace(group_idx=1, tokens_per_chunk=32),
        ]
    )
    # Req A is loading draft chunk "d0" (e.g. draft from 0 while target had local hit),
    # and target chunk "t0" is NOT in flight.
    sched._chunks_being_loaded = {"d0"}
    sched._maximal_prefix_lookup = lambda keys, *_a: len(keys)

    req_b = SimpleNamespace(request_id="req_b", _q38_draft_local=0)
    req_status = SimpleNamespace(
        req=req_b,
        req_context=SimpleNamespace(req_id="req_b"),
        num_locally_computed_tokens=0,
        group_states=[
            SimpleNamespace(offload_keys=["t0", "t1"]),
            SimpleNamespace(offload_keys=["d0", "d1"]),
        ],
    )

    ext = sched._lookup(req_status)
    # Target lookup succeeds (not deferred by in-flight draft key "d0").
    assert ext == 64
    # Draft key "d0" was restored before draft_tier_lookup, so _inflight_cut stops at 0.
    assert sched._chunks_being_loaded == {"d0"}
    assert getattr(req_b, pdc.TIER_ATTR) == (0, 0)
    assert sched.__dict__[pdc._TIER_TEL]["inflight_cuts"] == 1
