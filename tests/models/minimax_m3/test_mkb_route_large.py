# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE: a decode step whose bucket is in the MKB window and holds a request in
the indexer's large class runs at the smallest compile bucket above MAX_TOKENS, so the c32 layer ops can drop the
in-op large-class cond; and the "[mkb] step tally" large / bumped counts."""

import types

import numpy as np
import pytest

pytest.importorskip("jax")

from vllm_torchtpu.layers.core.sequence_layout import AllSequenceLayoutPlanner  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402
from vllm_torchtpu.runner import tpu_runner  # noqa: E402

PADS = [8, 16, 32, 48, 64, 128, 256, 512]


def _cfg(n=8, dcp=2):
    return mb.C32Cfg(axis="x", n=n, dcp=dcp, hq=8, d=128, topk=16, decode_rows=8, eps=1e-6, row0=0)


def _plan(kind="c32split", mode="attn", n=8, dcp=2):
    return types.SimpleNamespace(mode=mode, attn_kind=kind, ops={(kind, _cfg(n, dcp)): object()})


def test_large_class_rows_pinned():
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_ns

    assert mb.LARGE_CLASS_ROWS == c32_layer.LARGE_CLASS_ROWS == c32_ns.LARGE_CLASS_ROWS


def test_large_q_bound():
    assert mb.large_q_bound(_plan("c32split")) == 32  # lanes = 8 // 2 = 4 heads folded
    assert mb.large_q_bound(_plan("c32split", n=8, dcp=1)) == 16
    assert mb.large_q_bound(_plan("c32ns")) == 128
    assert mb.large_q_bound(_plan("c16")) is None
    assert mb.large_q_bound(_plan("c32split", mode="full")) is None
    assert mb.large_q_bound(None) is None
    assert mb.large_q_bound(object()) is None


def test_route_target():
    assert mb.route_target(PADS, 64) == 128
    assert mb.route_target(PADS, 48) == 64
    assert mb.route_target([8, 16, 64], 64) is None
    assert mb.route_target([128, 64, 8], 32) == 64  # unsorted input


@pytest.mark.parametrize(
    "natural, max_q, bound, lo, hi, skip, want",
    [
        (64, 40, 32, None, 64, frozenset(), 128),  # c32split large request at T64 -> served 128
        (64, 32, 32, None, 64, frozenset(), None),  # at the bound: small class, stays
        (48, 33, 32, None, 64, frozenset(), 128),
        (64, 129, 128, None, 64, frozenset(), 128),  # c32ns
        (64, 100, 128, None, 64, frozenset(), None),
        (128, 100, 32, None, 64, frozenset(), None),  # natural bucket already served
        (48, 40, 32, None, 64, frozenset({48}), None),  # SKIP bucket stays served at 48
        (48, 40, 32, 64, 64, frozenset(), None),  # below MIN: stays served
        (64, 40, 32, 48, 64, frozenset({48}), 128),
        (64, 40, None, None, 64, frozenset(), None),  # no bound (c16 / not armed)
    ],
)
def test_route_large_bucket(natural, max_q, bound, lo, hi, skip, want):
    lo = 0 if lo is None else lo
    assert mb.route_large_bucket(natural, max_q, PADS, bound=bound, min_tokens=lo, max_tokens=hi, skip=skip) == want


def test_route_large_bucket_no_larger_bucket():
    assert mb.route_large_bucket(64, 40, [8, 16, 32, 64], bound=32, min_tokens=0, max_tokens=64,
                                 skip=frozenset()) is None


def test_route_large_bucket_module_defaults(monkeypatch):
    monkeypatch.setattr(mb, "MAX_TOKENS", 64)
    monkeypatch.setattr(mb, "MIN_TOKENS", 48)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    assert mb.route_large_bucket(64, 40, PADS, bound=32) == 128
    assert mb.route_large_bucket(32, 40, PADS, bound=32) is None  # below MIN


def _armed_model(plan):
    """A runner-style top-level model: the plan sits on a submodule (arm()'s MiniMaxM3Model)."""
    inner = types.SimpleNamespace()
    inner.__dict__[mb.PLAN_ATTR] = plan
    top = types.SimpleNamespace(modules=lambda: iter([types.SimpleNamespace(), inner]))
    return top, inner


def test_arm_route_large(monkeypatch):
    from vllm_torchtpu import envs

    top, _ = _armed_model(_plan("c32split"))
    monkeypatch.setattr(mb, "MAX_TOKENS", 64)
    monkeypatch.setattr(mb, "_HOLDER", {})
    monkeypatch.setattr(mb, "_ROUTE", {"on": False})
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE", False, raising=False)
    assert mb.arm_route_large(top, PADS) is None and not mb.route_large()  # default off
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE", True, raising=False)
    assert mb.arm_route_large(top, PADS) == 32 and mb.route_large()
    assert mb.arm_route_large(top, [8, 16, 32, 64]) is None and not mb.route_large()  # nothing above MAX
    c16, _ = _armed_model(_plan("c16"))
    assert mb.arm_route_large(c16, PADS) is None and not mb.route_large()


def test_env_default_off(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE", raising=False)
    from vllm_torchtpu import envs

    assert envs.environment_variables["TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE"]() is False


def test_tally_large_and_bumped(monkeypatch):
    top, inner = _armed_model(_plan("c32split"))
    monkeypatch.setattr(mb, "_HOLDER", {})
    monkeypatch.setattr(mb, "_TALLY", {"mkb": {}, "served": {}, "large": {}, "bumped": {}, "n": 0})
    seen = []
    monkeypatch.setattr(mb, "applies", lambda m, t: seen.append(m) or 48 <= t <= 64)
    monkeypatch.setattr(mb, "TALLY_EVERY", 5)
    lines = []
    monkeypatch.setattr(mb.logger, "warning", lambda fmt, *a: lines.append(fmt % a))
    mb.note_bumped(64)
    for t, q in ((32, 40), (48, 8), (64, 40), (64, 33), (128, 40)):
        mb.tally(top, t, q)
    assert all(m is inner for m in seen)  # applies() reads the holder's plan
    assert mb._TALLY["mkb"] == {48: 1, 64: 2} and mb._TALLY["served"] == {32: 1, 128: 1}
    assert mb._TALLY["large"] == {64: 2}  # q_len > 32 on an MKB step; served steps never count
    assert lines == ["[mkb] step tally after 5 steps: mkb {48: 1, 64: 2} served {32: 1, 128: 1} large {64: 2} "
                     "bumped {64: 1}"]


def test_tally_c32ns_bound(monkeypatch):
    top, _ = _armed_model(_plan("c32ns"))
    monkeypatch.setattr(mb, "_HOLDER", {})
    monkeypatch.setattr(mb, "_TALLY", {"mkb": {}, "served": {}, "large": {}, "bumped": {}, "n": 0})
    monkeypatch.setattr(mb, "applies", lambda m, t: t <= 128)
    for q in (40, 128, 129):
        mb.tally(top, 128, q)
    mb.tally(top, 128)  # no q_len: not counted
    assert mb._TALLY["large"] == {128: 1}


# ---------------------------------------------------------------------------------------------------------- runner
class _Runner:
    """The runner state the ROUTE_LARGE helpers read (TPUModelRunner methods bound to a stand-in)."""

    _mkb_route_large_floor = tpu_runner.TPUModelRunner._mkb_route_large_floor
    _mkb_route_large_dp_tokens = tpu_runner.TPUModelRunner._mkb_route_large_dp_tokens
    _mkb_route_large_scope = tpu_runner.TPUModelRunner._mkb_route_large_scope

    def __init__(self, bound=32, lockstep=False, pads=PADS):
        self._mkb_route_large = bound
        self._dp_target_bucket = None
        self.num_tokens_paddings = list(pads)
        self.sequence_layout_planner = AllSequenceLayoutPlanner()
        self._lockstep = lockstep

    def _dp_lockstep_enabled(self):
        return self._lockstep


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setattr(mb, "MAX_TOKENS", 64)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    monkeypatch.setattr(mb, "_TALLY", {"mkb": {}, "served": {}, "large": {}, "bumped": {}, "n": 0})


def _plan_real(r, counts):
    counts = np.array(counts, dtype=np.int32)
    floor = r._mkb_route_large_floor(None, 0, counts)
    with r._mkb_route_large_scope(floor):
        return r.sequence_layout_planner.prepare_real(
            runner=r, scheduler_output=None, start_index=0, num_reqs=len(counts),
            num_scheduled_tokens_per_req=counts, total_num_scheduled_tokens=int(counts.sum()),
            use_max_model_len=True, target_num_reqs=8, padded_num_reqs=8)


def test_runner_floor_bumps_plan(window):
    r = _Runner()
    plan = _plan_real(r, [40, 8, 8])  # 56 tokens -> natural 64, a 40-token request (> 32)
    assert plan.global_padded_num_tokens == plan.local_padded_num_tokens == 128
    assert plan.token_slice == slice(0, 128)
    assert r._dp_target_bucket is None  # restored
    assert mb._TALLY["bumped"] == {64: 1}
    plan = _plan_real(r, [8, 8, 8, 8, 8, 8])  # small class: natural 48
    assert plan.global_padded_num_tokens == 48
    plan = _plan_real(r, [100, 8])  # natural 128: already served
    assert plan.global_padded_num_tokens == 128
    assert mb._TALLY["bumped"] == {64: 1}


def test_runner_floor_off_and_edges(window, monkeypatch):
    assert _plan_real(_Runner(bound=None), [40, 8]).global_padded_num_tokens == 48  # off: unchanged
    assert _plan_real(_Runner(pads=[8, 16, 32, 48, 64]), [40, 8]).global_padded_num_tokens == 48  # no bucket above
    assert _plan_real(_Runner(lockstep=True), [40, 8]).global_padded_num_tokens == 48  # DP: the all-reduce routes
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset({48}))
    assert _plan_real(_Runner(), [40, 8]).global_padded_num_tokens == 48
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    monkeypatch.setattr(mb, "MIN_TOKENS", 64)
    assert _plan_real(_Runner(), [40, 8]).global_padded_num_tokens == 48
    assert mb._TALLY["bumped"] == {}


def test_runner_floor_keeps_higher_dp_floor(window):
    r = _Runner()
    r._dp_target_bucket = 256
    with r._mkb_route_large_scope(128):
        assert r._dp_target_bucket == 256
    assert r._dp_target_bucket == 256


def test_runner_dp_tokens(window):
    r = _Runner(lockstep=True)
    so = types.SimpleNamespace(num_scheduled_tokens={"a": 40, "b": 8})
    assert r._mkb_route_large_dp_tokens(so, 48) == 128
    assert r._mkb_route_large_dp_tokens(types.SimpleNamespace(num_scheduled_tokens={"a": 8}), 48) == 48
    assert r._mkb_route_large_dp_tokens(types.SimpleNamespace(num_scheduled_tokens={"a": 100}), 100) == 100
    assert _Runner(bound=None, lockstep=True)._mkb_route_large_dp_tokens(so, 48) == 48
    assert _Runner(lockstep=True, pads=[8, 48, 64])._mkb_route_large_dp_tokens(so, 48) == 48
    assert mb._TALLY["bumped"] == {48: 1}
