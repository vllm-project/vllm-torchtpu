# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Fix E (producer_draft_cache) and FIX-H load-failure diversion."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.core import producer_draft_cache as pdc
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob
from vllm_torchtpu.offload.tier_classes import (
    SERVED_CLASSES,
    SERVED_CLASSES_DRAFT_CACHE,
    TierClass,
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
    class _FakeManager:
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
