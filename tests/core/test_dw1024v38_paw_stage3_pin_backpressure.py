"""Unit tests for dw1024v38: In-EngineCore PAW-aware Stage-3 producer pin
backpressure (`VLLM_TPU_STAGE3_MAX_PENDING_SENDS` &
`VLLM_TPU_STAGE3_MAX_PINNED_FRAC`).
"""

from __future__ import annotations

from collections import OrderedDict
import sys
import types
from types import SimpleNamespace

import pytest
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core import prefix_aware_scheduler as paw
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

if "vllm.v1.metrics.cache_hit_source" not in sys.modules:
    try:
        import vllm.v1.metrics.cache_hit_source  # noqa: F401
    except ModuleNotFoundError:
        _stub = types.ModuleType("vllm.v1.metrics.cache_hit_source")
        _stub.CacheHitSource = SimpleNamespace  # type: ignore[attr-defined]
        sys.modules["vllm.v1.metrics.cache_hit_source"] = _stub

from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)


def _make_req(req_id: str, *, computed: int = 0, status=RequestStatus.WAITING):
    return SimpleNamespace(
        request_id=req_id,
        num_computed_tokens=computed,
        num_prompt_tokens=16384,
        num_tokens=16384,
        status=status,
        kv_transfer_params=None,
    )


def test_raiden_scheduler_stage3_pending_send_pressure_distinct_blocks():
    sched = object.__new__(tc.TPURaidenConnectorScheduler)
    sched.is_producer = True
    sched._stage3_finished_sends = OrderedDict(
        [
            ("r1", (1, (10, 11, 12, 13), 512, {})),
            # Shares blocks 10, 11 with r1 (common prefix pinned once)
            ("r2", (2, (10, 11, 20, 21), 512, {})),
        ]
    )
    sched._stage3_send_slot = {}
    sched._hold_sends = {}
    sched._hold_freed = []

    assert sched.stage3_pending_send_pressure(count_blocks=False) == (2, 0)
    assert sched.stage3_pending_send_pressure(count_blocks=True) == (2, 6)

    # Releasing r1 drops pending sends to 1 and distinct blocks to 4.
    sched.update_connector_output(SimpleNamespace(finished_sending={"r1"}))
    assert sched.stage3_pending_send_pressure(count_blocks=True) == (1, 4)

    # Consumer always reports (0, 0).
    sched.is_producer = False
    assert sched.stage3_pending_send_pressure(count_blocks=True) == (0, 0)


def test_multi_connector_forwards_stage3_pending_send_pressure():
    mc = object.__new__(TPUMultiConnector)
    c_pd = SimpleNamespace(
        stage3_pending_send_pressure=lambda *, count_blocks=False: (
            (5, 1200) if count_blocks else (5, 0)
        )
    )
    c_off = SimpleNamespace()  # Offloading child has no stage3 method
    mc._connectors = [c_pd, c_off]
    assert mc.stage3_pending_send_pressure(count_blocks=False) == (5, 0)
    assert mc.stage3_pending_send_pressure(count_blocks=True) == (5, 1200)


def test_paw_stage3_bp_env_validation(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_STAGE3_MAX_PENDING_SENDS", raising=False)
    monkeypatch.delenv("VLLM_TPU_STAGE3_MAX_PINNED_FRAC", raising=False)
    assert paw._stage3_max_pending_sends_from_env() == 0
    assert paw._stage3_max_pinned_frac_from_env() == 0.0

    monkeypatch.setenv("VLLM_TPU_STAGE3_MAX_PENDING_SENDS", "36")
    monkeypatch.setenv("VLLM_TPU_STAGE3_MAX_PINNED_FRAC", "0.35")
    assert paw._stage3_max_pending_sends_from_env() == 36
    assert paw._stage3_max_pinned_frac_from_env() == pytest.approx(0.35)

    monkeypatch.setenv("VLLM_TPU_STAGE3_MAX_PINNED_FRAC", "1.0")
    with pytest.raises(ValueError, match="VLLM_TPU_STAGE3_MAX_PINNED_FRAC"):
        paw._stage3_max_pinned_frac_from_env()

    monkeypatch.setenv("VLLM_TPU_STAGE3_MAX_PENDING_SENDS", "-2")
    with pytest.raises(ValueError, match="VLLM_TPU_STAGE3_MAX_PENDING_SENDS"):
        paw._stage3_max_pending_sends_from_env()


class _DummyBase:
    def _handle_blocked_waiting_request(self, request) -> bool:
        return True


class _FakePawScheduler(paw._PrefixAwareMixin, _DummyBase):
    pass


def _make_fake_sched(
    *,
    max_sends: int = 0,
    max_frac: float = 0.0,
    pending_sends: int = 0,
    pinned_blocks: int = 0,
    total_blocks: int = 10000,
    running: list | None = None,
    held_ids: set[str] | None = None,
):
    s = object.__new__(_FakePawScheduler)
    s._stage3_max_pending_sends = max_sends
    s._stage3_max_pinned_frac = max_frac
    s._stage3_bp_pending_sends = 0
    s._stage3_bp_pinned_blocks = 0
    s._stage3_bp_admitted_step = 0
    s._stage3_bp_holds = 0
    s._stage3_bp_last_log_t = 0.0
    s.running = list(running or [])
    s.connector = SimpleNamespace(
        stage3_pending_send_pressure=lambda *, count_blocks=False: (
            pending_sends,
            pinned_blocks if count_blocks else 0,
        )
    )
    s.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(num_gpu_blocks=total_blocks)
    )
    held = set(held_ids or ())
    s._holds_kv_blocks = lambda r: r.request_id in held
    s._refresh_stage3_send_bp()
    return s


def test_paw_stage3_bp_caps_fresh_sends_without_blocking_resumed_or_burst():
    # Cap = 10; 7 pending + 1 running => room for exactly 2 fresh requests in this step!
    s = _make_fake_sched(max_sends=10, pending_sends=7, running=[_make_req("run0")])
    assert s._handle_blocked_waiting_request(_make_req("fresh1")) is True
    assert s._handle_blocked_waiting_request(_make_req("fresh2")) is True
    # 3rd fresh request hits effective=10 -> held!
    assert s._handle_blocked_waiting_request(_make_req("fresh3")) is False
    # Already-computed (resumed/preempted) or KV-holding requests NEVER blocked!
    assert s._handle_blocked_waiting_request(_make_req("resumed", computed=4096)) is True
    s_held = _make_fake_sched(
        max_sends=10, pending_sends=15, held_ids={"holding_req"}
    )
    assert s_held._handle_blocked_waiting_request(_make_req("holding_req")) is True
    assert s_held._handle_blocked_waiting_request(_make_req("fresh_blocked")) is False


def test_paw_stage3_bp_caps_pinned_frac_and_unblocks_on_drain():
    # 35% of 10,000 blocks = 3,500 blocks.
    s = _make_fake_sched(
        max_frac=0.35, pending_sends=12, pinned_blocks=3600, total_blocks=10000
    )
    assert s._handle_blocked_waiting_request(_make_req("fresh1")) is False
    # Even if pinned_blocks > 0 somehow with 0 pending sends, NEVER deadlock:
    s0 = _make_fake_sched(
        max_frac=0.35, pending_sends=0, pinned_blocks=9000, total_blocks=10000
    )
    assert s0._handle_blocked_waiting_request(_make_req("fresh1")) is True
    # Once sends drain below 3,500 blocks, fresh requests admit immediately:
    s_ok = _make_fake_sched(
        max_frac=0.35, pending_sends=8, pinned_blocks=2400, total_blocks=10000
    )
    assert s_ok._handle_blocked_waiting_request(_make_req("fresh1")) is True
