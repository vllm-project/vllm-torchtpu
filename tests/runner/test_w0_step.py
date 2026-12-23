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
"""q38 W0: the switch, the guard, the bucket override, the table fill, the
shadow and read-back schedule and the step routing (runner/w0_step.py,
runner/w0_tables.py, runner/w0_check.py)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.runner import w0_check, w0_interface, w0_step, w0_tables
from vllm_torchtpu.runner.w0_check import Schedule

K = 3
W = K + 1


def _classify(rows, spec=None, ctx=None, hooks=(), **kw):
    spec = [K] * len(rows) if spec is None else spec
    ctx = [100] * len(rows) if ctx is None else ctx
    args = {"num_chunks": 1, "embeds": False}
    args.update(kw)
    return w0_step.classify(rows, spec, K, context_lens=ctx, hooks=list(hooks), **args)


# The switch -----------------------------------------------------------------


@pytest.mark.parametrize("raw", ["", "0", "off", "  "])
def test_switch_off(raw):
    assert w0_check.parse_options(raw)[0] == "off"


def test_switch_modes_and_options():
    mode, s = w0_check.parse_options("shadow")
    assert mode == "shadow" and s == Schedule()
    mode, s = w0_check.parse_options(
        "serve,shadow_first=8,shadow_every=128,readback_every=64,plant=3"
    )
    assert mode == "serve"
    assert (s.first, s.every, s.readback, s.plant, s.pieces) == (8, 128, 64, 3, 0)
    assert w0_check.parse_options("shadow,pieces=1")[1].pieces == 1
    assert w0_check.parse_options("shadow;strict")[1] == Schedule(strict=1)
    assert w0_check.parse_options("shadow,strict=0")[1].strict == 0
    # A recipe's comma-separated server environment carries ";" instead.
    assert w0_check.parse_options("shadow;plant=33;pieces=1")[1] == Schedule(
        plant=33, pieces=1
    )


@pytest.mark.parametrize(
    "raw", ["on", "shadow,every=4", "shadow,plant=-1", "serve,plant"]
)
def test_switch_refuses_unknown_values(raw):
    with pytest.raises(ValueError):
        w0_check.parse_options(raw)


def test_switch_unset_creates_nothing(monkeypatch):
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "", raising=False)
    assert w0_step.maybe_create(SimpleNamespace()) is None


def test_switch_set_that_cannot_arm_is_not_loaded_unless_strict(monkeypatch):
    """Flash Ruling 194 L904: a set switch that cannot arm leaves W0 not loaded
    (one NOT LOADED line, counted, every hook inert) and stock serving; under
    strict it raises. A switch that does not parse gives no W0 unless it
    names strict."""
    errors = []
    monkeypatch.setattr(
        w0_step.logger, "error", lambda fmt, *a: errors.append(fmt % a), raising=False
    )
    runner = SimpleNamespace(
        speculative_config=None,
        max_num_reqs=64,
        max_num_tokens=256,
        _dp_lockstep_enabled=lambda: False,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "shadow;strict", raising=False)
    with pytest.raises(RuntimeError, match="cannot arm"):
        w0_step.maybe_create(runner)
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "shadow", raising=False)
    w = w0_step.maybe_create(runner)
    assert w.not_loaded[0] == "init" and "cannot arm" in w.not_loaded[1]
    assert w.refusals == {"load:init": 1}
    (line,) = errors
    assert line.startswith("q38 W0 NOT LOADED (init, rank -1): VLLM_TPU_W0='shadow'")
    assert line.endswith("stock serves every step; W0 allocated nothing on the device")
    _assert_inert(w)
    errors.clear()
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "shadow;every=4", raising=False)
    assert w0_step.maybe_create(runner) is None
    assert errors[0].startswith("q38 W0 NOT LOADED (init, rank -1): VLLM_TPU_W0 option")
    monkeypatch.setattr(
        w0_step.envs, "VLLM_TPU_W0", "shadow;every=4;strict", raising=False
    )
    with pytest.raises(ValueError, match="option 'every=4'"):
        w0_step.maybe_create(runner)


def _assert_inert(w):
    """A W0 that is not loaded leaves every step to stock: the guard decides
    nothing (no bucket override, no pending step), try_forward runs stock, the
    bind and the warm-up do nothing, and the runner's attributes are as they
    were."""
    r, sched = _runner(40)
    before = dict(vars(r))
    w.decide(r, sched, 1)
    assert w.pending is None and r._dp_target_bucket is None and not r._w0_e_step
    assert w.try_forward(r, torch.zeros(256), torch.zeros(256), None, None, {}) == (
        False,
        None,
    )
    w.bind_and_warmup(r)
    w.warmup(r)
    assert vars(r) == before


def test_switch_is_ignored_by_the_compile_key():
    from vllm_torchtpu.compilation.tpu_compiler import (
        _TPU_COMPILE_ENV_IGNORED,
        _tpu_compile_env_factors,
    )

    assert "VLLM_TPU_W0" in _TPU_COMPILE_ENV_IGNORED
    assert "VLLM_TPU_W0" not in _tpu_compile_env_factors()


# The guard ------------------------------------------------------------------


@pytest.mark.parametrize("reqs", [64, 63, 57, 40, 33])
def test_guard_takes_uniform_steps_of_33_to_64(reqs):
    assert _classify([W] * reqs) == ("E", None)


@pytest.mark.parametrize("reqs", [32, 16, 1])
def test_guard_leaves_128_rows_or_fewer_to_stock(reqs):
    assert _classify([W] * reqs) == ("stock", "low_rows")


def test_guard_ignores_the_verification_mode():
    # w0_standin.classify refuses real verification; W0's guard never asks.
    assert _classify([W] * 40) == ("E", None)


def test_guard_declines_debug_hooks_and_requests_without_state():
    assert _classify([W] * 40, hooks=["VLLM_TPU_LAYER_DIGEST"]) == (
        "stock",
        "debug_hook",
    )
    ctx = [100] * 39 + [0]
    assert _classify([W] * 40, ctx=ctx) == ("stock", "no_state")


def test_guard_declines_mixed_short_chunked_and_embeds():
    assert _classify([W] * 39 + [9]) == ("stock", "mixed")
    assert _classify([W] * 39 + [1])[0] == "stock"
    assert _classify([W] * 40, spec=[K] * 39 + [2]) == ("stock", "other")
    assert _classify([W] * 40, num_chunks=2) == ("stock", "other")
    assert _classify([W] * 40, embeds=True) == ("stock", "embeds")


def test_debug_hooks_on_reads_the_four_switches(monkeypatch):
    for name in w0_step.DEBUG_HOOKS:
        monkeypatch.setattr(w0_step.envs, name, 0, raising=False)
    assert w0_step.debug_hooks_on() == []
    monkeypatch.setattr(
        w0_step.envs, "VLLM_TPU_QSA_DCP_MERGE_CHECK", True, raising=False
    )
    assert w0_step.debug_hooks_on() == ["VLLM_TPU_QSA_DCP_MERGE_CHECK"]


# The bucket override ----------------------------------------------------------


def _runner(reqs, rows=W, ctx=100, warm=True):
    ids = [f"r{i}" for i in range(reqs)]
    r = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=reqs, req_ids=ids, num_computed_tokens_cpu=np.full(64, ctx)
        ),
        supports_mm_inputs=False,
        max_num_tokens=256,
        _dp_target_bucket=None,
        _w0_e_step=False,
    )
    if warm:
        r.warmup_done = True
    sched = SimpleNamespace(
        num_scheduled_tokens={i: rows for i in ids},
        scheduled_spec_decode_tokens={i: [0] * K for i in ids},
    )
    return r, sched


def _w0(mode="serve", schedule=None):
    w = object.__new__(w0_step.W0)
    w.mode = mode
    w.schedule = schedule or Schedule()
    w.k = K
    w.active = True
    w.pending = None
    w.counts = {"warmup": {}, "serving": {}}
    w.eligible = {"warmup": 0, "serving": 0}
    w.served = 0
    w.shadows = 0
    w.host_pack = None
    w.watch = w0_check.StepWatch()
    w.other_roles = []
    w.program_steps = 0
    w.verdicts = []
    w.hash_state = "one"
    w.tp = None
    w.readbacks = {True: 0, False: 0}
    w.refusals = {}
    w.strict_error = None
    w.not_loaded = None
    w.entry_ns = []
    return w


def test_override_on_eligible_steps_only(monkeypatch):
    """The 256-row bucket for an eligible step: in serve mode's serving phase
    only for a step the core flagged (an unflagged one is stock's, in its own
    bucket), in warm-up and in shadow mode for every eligible step; never for
    a step of fewer requests than ``min_live``."""
    monkeypatch.setattr(w0_step, "debug_hooks_on", lambda: [])
    w = _w0()
    r, s = _runner(40)
    s.w0 = SERVE
    w.decide(r, s, 1)
    assert r._dp_target_bucket == 256 and r._w0_e_step is True
    assert w.pending.kind == "E" and w.pending.phase == "serving"
    assert w.pending.flag == SERVE and w.last == (1, False)
    r, s = _runner(40)
    w.decide(r, s, 1)
    assert r._dp_target_bucket is None and r._w0_e_step is False
    assert w.pending.kind == "E" and w.pending.flag is None
    for mode, warm in (("shadow", True), ("serve", False)):
        w = _w0(mode)
        r, s = _runner(40, warm=warm)
        w.decide(r, s, 1)
        assert r._dp_target_bucket == 256 and r._w0_e_step is True, mode
    w = _w0()
    r, s = _runner(20)
    s.w0 = SERVE
    w.decide(r, s, 1)
    assert r._dp_target_bucket is None and r._w0_e_step is False
    assert w.pending.kind == "stock" and w.pending.reason == "low_rows"


def test_override_needs_the_object_active(monkeypatch):
    monkeypatch.setattr(w0_step, "debug_hooks_on", lambda: [])
    w = _w0()
    w.active = False
    r, s = _runner(40)
    w.decide(r, s, 1)
    assert w.pending is None and r._w0_e_step is False


# Routing ---------------------------------------------------------------------------


# A serving step the engine core flagged "serve" (serve mode, core/w0_core.py).
SERVE = ("serve", 1, 64)


def _route(w, reqs=40, rows=256, phase="serving", flag=None):
    w.pending = w0_step.Pending("E", None, reqs, phase, [100] * reqs, flag=flag)
    runner = SimpleNamespace(max_num_tokens=256)
    return w.try_forward(
        runner, torch.zeros(rows, dtype=torch.int32), torch.zeros(rows), None, None, {}
    )


def test_shadow_mode_runs_the_program_only_on_shadow_steps(monkeypatch):
    w = _w0("shadow", Schedule(first=2, every=4))
    calls = []
    monkeypatch.setattr(
        w,
        "_shadow_step",
        lambda *a: calls.append("shadow") or ("m", "s"),
        raising=False,
    )
    monkeypatch.setattr(w, "_step", lambda *a: calls.append("step"), raising=False)
    got = [_route(w)[0] for _ in range(9)]
    # k = 0, 1 (first two), then 4 and 8.
    assert got == [True, True, False, False, True, False, False, False, True]
    assert calls == ["shadow"] * 4
    assert w.counts["serving"]["stock:not_shadow"] == 5


def test_serve_mode_serves_the_returned_rows_without_a_read_back(monkeypatch):
    """Serve mode: the core's flags decide (a "shadow" step, then "serve"
    steps); a served step hands the tail the program's own returned rows,
    writes the engine's sink with no plant and no host operand, pushes
    nothing to the watch and reads nothing back (S2); its gathered summary
    is kept for rank 0's report. An unflagged step is stock's."""
    w = _w0("serve", Schedule(first=1, every=0, readback=2))
    w.sink = "sink"
    w.plant_off = "off"
    seen, rb = [], []
    monkeypatch.setattr(w, "_shadow_step", lambda *a: ("m", "s"), raising=False)

    def step(i, p, kw, plant, sk, host_pack=None):
        seen.append((plant, sk, host_pack))
        n = len(seen)
        return (f"mixed{n}", f"streams{n}", "x", "sel", f"summary{n}")

    monkeypatch.setattr(w, "_step", step, raising=False)
    monkeypatch.setattr(
        w, "_readback_before", lambda kw: rb.append("b") or ("p", "c"), raising=False
    )
    flags = [("shadow", 1, 64)] + [("serve", n, 64) for n in (2, 3, 4, 5)]
    outs = [_route(w, flag=f) for f in flags]
    assert outs[0] == (True, ("m", "s"))  # the shadow step
    assert [o[1] for o in outs[1:]] == [
        (f"mixed{n}", f"streams{n}") for n in (1, 2, 3, 4)
    ]
    assert seen == [("off", "sink", None)] * 4
    assert rb == [] and not w.watch.pending and w.served == 4
    assert w.program_steps == 4 and w.summary == "summary4" and w.last == (5, True)
    assert _route(w) == (False, None)
    assert w.counts["serving"] == {"shadow": 1, "served": 4, "stock:core": 1}


def test_routing_declines_other_buckets_and_differing_hashes(monkeypatch):
    """A flagged step every rank leaves to stock at a check of shared inputs
    or agreed state: another bucket, differing hashes (rank 0 reports it did
    not run)."""
    w = _w0("serve")
    assert _route(w, rows=192, flag=SERVE) == (False, None)
    assert w.counts["serving"]["stock:bucket"] == 1 and w.last == (1, False)
    w.hash_state = "differ"
    w.schedule = Schedule(first=0, every=0)
    assert _route(w, flag=SERVE) == (False, None)
    assert w.counts["serving"]["stock:hash_differ"] == 1


def test_stock_steps_are_counted_by_reason():
    w = _w0()
    w.pending = w0_step.Pending("stock", "low_rows", 20, "serving", [])
    assert w.try_forward(None, None, None, None, None, {}) == (False, None)
    assert w.counts["serving"] == {"stock:low_rows": 1}


# The bound program's spec -----------------------------------------------------


def _double_spec(**kw):
    from vllm_torchtpu.runner import w0_interface as wi

    types = ("linear_attention",) * 3 + ("full_attention",) + ("linear_attention",) * 4
    b = wi.Binding(
        rows=16,
        requests=4,
        window=4,
        hidden=8,
        hc=4,
        num_layers=len(types),
        layer_types=types,
        ratio=4,
        token_topk=16,
        tp=8,
        sink_rows=17,
        pool_pages=6,
    )
    p = wi.TestDoubleProgram(b, page_rows=512, ssm_rows=384, conv_rows=16)
    return type(p.spec)(**{**p.spec.__dict__, **kw}), b


def test_check_spec_takes_the_double_and_refuses_what_it_cannot_bind():
    from vllm_torchtpu.runner import w0_interface as wi

    spec, b = _double_spec()
    cls = w0_step.check_spec(spec, b, 384, 16, "shadow")
    assert cls.name == "gdn" and cls.span_rows == 512
    with pytest.raises(RuntimeError, match="page geometry"):
        w0_step.check_spec(spec, b, 384, 32, "shadow")
    g = spec.gdn_fill
    bad, _ = _double_spec(gdn_fill=wi.GdnFill(g.req_cap, g.rpt, g.period, (1, 2, 4)))
    with pytest.raises(RuntimeError, match="GDN fill's layers"):
        w0_step.check_spec(bad, b, 384, 16, "shadow")
    bad, _ = _double_spec(gdn_fill=None)
    with pytest.raises(RuntimeError, match="no GDN fill"):
        w0_step.check_spec(bad, b, 384, 16, "shadow")
    extra = spec.span_classes + (wi.SpanClass("qsa_kv", None, ()),)
    bad, _ = _double_spec(span_classes=extra)
    with pytest.raises(RuntimeError, match="qsa_kv"):
        w0_step.check_spec(bad, b, 384, 16, "shadow")
    with pytest.raises(RuntimeError, match="serve refused"):
        w0_step.check_spec(spec, b, 384, 16, "serve")
    walked, _ = _double_spec(rev="abc", walk_snap="abc", serve_ok=True)
    assert w0_step.check_spec(walked, b, 384, 16, "serve").name == "gdn"


def test_mesh_order_must_be_the_programs():
    tpu7x = (0, 1, 6, 7, 2, 3, 4, 5)  # a tpu7x host's ranks by device id
    w0_step.check_mesh_order(tpu7x, tpu7x)
    w0_step.check_mesh_order(tpu7x, None)  # the double takes any order
    with pytest.raises(RuntimeError, match="built for"):
        w0_step.check_mesh_order(tpu7x, tuple(range(8)))
    with pytest.raises(RuntimeError, match="built for"):
        w0_step.check_mesh_order(tuple(range(8)), tpu7x)


def test_step_watch_logs_the_meta_lanes_and_lane_2_refuses_nothing():
    """cmp-qsainside L695: list1's overflow OR (meta lane 2) is set on every
    live step by design; it is logged and counted, never disarming."""
    watch = w0_check.StepWatch()
    meta = np.zeros((8, 128), np.int32)
    meta[0, :3] = [140, 3700, 1]
    watch.push(7, "serving", ("a",), W, meta, None)
    (line,) = watch.drain(lambda t: t)
    assert line.startswith("META serving step 7: lanes 0-2 = 140, 3700, 1")
    assert watch.overflow_steps == 1 and watch.overcap_steps == 0
    assert watch.seen is None
    watch.disarm(False)
    assert watch.disarmed is None
    # The experts item's worst case is live.
    meta[0, :2] = [142, 3760]
    watch.push(8, "serving", ("a",), W, meta, None)
    assert len(watch.drain(lambda t: t)) == 1 and watch.seen is None
    assert (watch.meta_steps, watch.overflow_steps) == (2, 2)


@pytest.mark.parametrize(
    "words, why",
    [
        # An unwritten buffer, and d298d153's bit patterns (float words).
        ([0, 0, 0], "lane 0 = 0 outside 1-142; lane 1 = 0 outside 1-3760"),
        ([0, 120, 0], "lane 0 = 0 outside 1-142"),
        ([12, 0, 1], "lane 1 = 0 outside 1-3760"),
        (
            [1065353216, 1065353216, 1],
            "lane 0 = 1065353216 outside 1-142; lane 1 = 1065353216 outside 1-3760",
        ),
        ([-1, 50, 0], "lane 0 = -1 outside 1-142"),
        ([142, 3761, 0], "lane 1 = 3761 outside 1-3760"),
    ],
)
def test_step_watch_disarms_on_meta_not_live(words, why):
    """Flash Ruling 148 L711: lane 0 in 1-142 and lane 1 in 1-3,760 on every
    rank and step; outside, "meta not live", counted, and disarmed (with no
    cap form stated too)."""
    watch = w0_check.StepWatch()
    meta = np.zeros((8, 128), np.int32)
    meta[0, : len(words)] = words
    watch.push(3, "serving", ("a",), W, meta, None)
    lines = watch.drain(lambda t: t)
    assert lines[1] == (
        f"META NOT LIVE serving step 3: {why}; the program is disarmed for the "
        "rest of the run"
    )
    watch.disarm(watch.seen is not None)
    assert watch.meta_dead_steps == 1 and watch.disarmed.startswith("meta not live")


def _fin(rows, live, lane=1, flags=(), flag=1):
    fin = np.zeros((rows, 128), np.int32)
    fin[:live, lane] = 1
    for r in flags:
        fin[r, 0] = flag
    return fin


@pytest.mark.parametrize(
    "fin, fires",
    [
        (_fin(16, 8), None),
        (_fin(16, 8, flags=(5,)), None),  # a flagged live row is still live
        (np.zeros((16, 128), np.int32), "unlike the live mask of 8 rows on 8 rows"),
        (
            np.ones((16, 128), np.int32),
            "unlike the live mask of 8 rows on 8 rows (first row 8",
        ),
        (_fin(16, 4), "on 4 rows (first row 4: 0)"),  # another step's rows
        (_fin(16, 12), "on 4 rows (first row 8: 1)"),
        (np.zeros((16, 1), np.int32), "has no lane 1"),
        # Compare's lane 0 terms: 0 or 1, and 0 on every pad row.
        (_fin(16, 8, flags=(2,), flag=2), "lane 0 not 0 or 1 on 1 rows (first row 2)"),
        (_fin(16, 8, flags=(10,)), "lane 0 set on 1 pad rows (first row 10)"),
    ],
)
def test_step_watch_disarms_on_fin_not_live(fin, fires):
    """Flash Ruling 148 L711, the proposed ex.fin form: lane 1 of row r is 1
    for each live row, 0 for each pad row; a mismatch disarms."""
    watch = w0_check.StepWatch(fin_live=w0_check.FinLive())
    meta = np.zeros((8, 128), np.int32)
    meta[0, :2] = [10, 100]
    watch.push(4, "serving", ("a", "b"), W, meta, fin)
    lines = watch.drain(lambda t: t)
    watch.disarm(watch.seen is not None)
    assert watch.fin_steps == 1
    if fires is None:
        assert not any("NOT LIVE" in ln for ln in lines) and watch.disarmed is None
    else:
        (line,) = [ln for ln in lines if ln.startswith("FIN NOT LIVE")]
        assert fires in line, line
        assert watch.fin_dead_steps == 1 and watch.disarmed.startswith(
            "ex.fin not live"
        )


def test_fin_live_count_form_and_the_sidecar():
    count = w0_check.FinLive(form="live_count")
    fin = np.zeros((16, 128), np.int32)
    fin[0, 1] = 8
    assert count.mismatch(fin, 8) is None
    assert count.mismatch(fin, 9) == "live count 8, 9 expected"
    from vllm_torchtpu.runner import w0_program

    assert w0_program.fin_live_of(None) is None
    assert w0_program.fin_live_of({"form": "live_mask"}) == w0_check.FinLive()
    assert w0_program.fin_live_of({"form": "live_count", "lane": 2}) == (
        w0_check.FinLive(lane=2, form="live_count")
    )
    with pytest.raises(RuntimeError, match="not known"):
        w0_program.fin_live_of({"form": "flag"})


@pytest.mark.parametrize(
    "refusal, words, fires",
    [
        (w0_check.CapRefusal(), [142, 3760, 1], None),
        (w0_check.CapRefusal(), [143, 100, 0], "entries 143 > slots cap 142"),
        (w0_check.CapRefusal(), [10, 3841, 1], "sorted rows 3841 > sorted cap 3840"),
        # The caps lowered (Ruling 147 L702's control): a routing past each.
        (
            w0_check.CapRefusal(slots_cap=4, sorted_cap=10),
            [5, 3, 0],
            "entries 5 > slots cap 4",
        ),
        (
            w0_check.CapRefusal(slots_cap=4, sorted_cap=10),
            [2, 11, 0],
            "sorted rows 11 > sorted cap 10",
        ),
        (w0_check.CapRefusal(dropped_lane=3), [100, 2000, 1, 0], None),
        (w0_check.CapRefusal(dropped_lane=3), [1, 1, 0, 7], "7 rows dropped (meta[3])"),
    ],
)
def test_step_watch_disarms_on_rows_dropped_at_a_cap(refusal, words, fires):
    """Flash Ruling 147 L702: either form (pre-clamp counts over the caps, or
    a dropped-count lane) fires the watch; lane 2 never does."""
    watch = w0_check.StepWatch(refusal=refusal)
    meta = np.zeros((8, 128), np.int32)
    meta[0, : len(words)] = words
    watch.push(5, "serving", ("a",), W, meta, None)
    lines = watch.drain(lambda t: t)
    watch.disarm(watch.seen is not None)
    if fires is None:
        assert len(lines) == 1 and watch.disarmed is None
    else:
        assert lines[1].startswith("OVERCAP serving step 5: " + fires)
        assert watch.overcap_steps == 1 and fires in watch.disarmed


def test_cap_form_from_the_sidecar():
    assert wp_cap(None) is None
    assert wp_cap({"form": "pre_clamp"}) == w0_check.CapRefusal(142, 3840)
    assert wp_cap({"form": "dropped_lane", "lane": 3}).dropped_lane == 3
    # Compare's form from the next cut: lane 3, the rows dropped.
    lane3 = wp_cap({"form": "dropped_lane"})
    assert lane3 == w0_check.CapRefusal(dropped_lane=w0_check.META_DROPPED)
    words = np.zeros(8, np.int32)
    words[w0_check.META_OVERCAP] = 1  # the tile overflow OR: never refuses
    assert lane3.dropped(words) is None
    words[w0_check.META_DROPPED] = 2
    assert lane3.dropped(words) == "2 rows dropped (meta[3])"
    with pytest.raises(RuntimeError, match="not known"):
        wp_cap({"form": "other"})


def wp_cap(spec):
    from vllm_torchtpu.runner import w0_program

    return w0_program.cap_refusal_of(spec)


def test_step_watch_reads_the_refusal_flag_and_rowfinite_rows():
    watch = w0_check.StepWatch(refusal=w0_check.CapRefusal(dropped_lane=2))
    meta = np.zeros(8, np.int32)
    meta[:2] = [10, 100]
    rf = np.zeros(16, np.int32)
    host = lambda t: t  # noqa: E731
    watch.push(1, "serving", ("a", "b", "c", "d"), W, meta, rf)
    assert [ln.split(":")[0] for ln in watch.drain(host)] == ["META serving step 1"]
    assert watch.seen is None
    watch.disarm(False)
    assert watch.disarmed is None
    # A flag per row names the requests (rows 5 and 9 of 4-row windows).
    rf2 = rf.copy()
    rf2[[5, 9]] = 1
    watch.push(2, "serving", ("a", "b", "c", "d"), W, meta, rf2)
    (_, line) = watch.drain(host)
    assert "2 live rows" in line and "['b', 'c']" in line
    # A count names none.
    watch.push(3, "serving", ("a",), W, None, np.array([3], np.int32))
    (line,) = watch.drain(host)
    assert "3 live rows" in line and "not named" in line
    assert (watch.rowfinite_steps, watch.rowfinite_rows) == (2, 5)
    # The refusal flag (here on lane 2): counted, logged with its step,
    # disarming once the ranks agree.
    over = meta.copy()
    over[w0_check.META_OVERCAP] = 1
    watch.push(4, "serving", ("a",), W, over, None)
    (_, line) = watch.drain(host)
    assert line.startswith("OVERCAP serving step 4")
    assert watch.overcap_steps == 1 and watch.disarmed is None
    watch.disarm(True)
    assert watch.disarmed == (
        "rows dropped at a cap at serving step 4: 1 rows dropped (meta[2])"
    )
    # Another rank's flag disarms this one too.
    other = w0_check.StepWatch()
    other.disarm(True)
    assert "another rank" in other.disarmed


def test_step_watch_reads_compares_counter_outputs():
    """Compare's ex.meta [8, 128] (row 0: most entries, most sorted rows,
    over-cap OR) and ex.fin [rows, 128] (lane 0 a flag a row)."""
    watch = w0_check.StepWatch(refusal=w0_check.CapRefusal())
    meta = np.zeros((8, 128), np.int32)
    meta[0, :3] = [120, 3100, 0]
    fin = np.zeros((16, 128), np.int32)
    fin[6, :] = 1
    watch.push(1, "serving", ("a", "b", "c", "d"), W, meta, fin)
    (_, line) = watch.drain(lambda t: t)
    assert "1 live rows" in line and "['b']" in line
    assert (watch.max_entries, watch.max_sorted) == (120, 3100)
    meta2 = meta.copy()
    meta2[0, :3] = [143, 3840, 1]
    watch.push(2, "serving", ("a",), W, meta2, None)
    (_, line, dead) = watch.drain(lambda t: t)
    assert "entries 143 > slots cap 142" in line and watch.seen is not None
    assert dead.startswith("META NOT LIVE") and "rows dropped" in watch.seen
    assert (watch.max_entries, watch.max_sorted) == (143, 3840)


def test_rowfinite_read_on_every_rank_named_on_rank_0():
    """Every rank reads ex.fin (Flash Ruling 148 L711, Flash Ruling 204 L945),
    with or without a liveness form; rank 0 alone names the rowfinite rows."""
    w = _w0()
    w.other_roles = ["rowfinite", "meta"]
    pushed = []
    w.watch.push = lambda *a: pushed.append(a)
    d = w0_step.Pending("E", None, 1, "serving", [10], ("r0",))
    outs = ("m", "s", "x", "sel", "FIN", "META")
    for fin_live in (None, w0_check.FinLive()):
        w.watch.fin_live = fin_live
        for rank in (3, 0):
            w.tp = SimpleNamespace(rank_in_group=rank, world_size=8)
            w._watch_push(d, outs)
            assert w.watch.name_rows is (rank == 0)
    assert [(a[4], a[5]) for a in pushed] == [("META", "FIN")] * 4


def _summary(meta: torch.Tensor, live_rows: int = 160) -> torch.Tensor:
    """One rank's gathered summary ([1, 16]) of a served step over ``meta``."""
    fin = torch.zeros(256, 128, dtype=torch.int32)
    fin[:live_rows, 1] = 1
    lr = torch.tensor([live_rows], dtype=torch.int32)
    plant = torch.zeros(4, dtype=torch.int32)
    return w0_step.serve_summary(
        meta,
        fin,
        torch.ones(256, 8),
        lr,
        plant,
        w0_check.FinLive(1, "live_mask"),
        window=K + 1,
    )[None]


def test_serve_mode_reports_a_refusal_flag_step(monkeypatch):
    """Serve mode: rows dropped at a cap on a served step reach rank 0's
    report as that step's fault (the core fails its requests and turns W0
    off); the ranks do not disarm on their own, so the next flagged step
    still enters."""
    w = _w0("serve", Schedule(first=0, every=0, readback=0))
    w.watch.refusal = w0_check.CapRefusal(dropped_lane=w0_check.META_DROPPED)
    w.sink = "sink"
    w.plant_off = "off"
    w.summary_order = (0,)
    flags = [0, 1, 0]

    def step(i, p, kw, plant, sk, host_pack=None):
        meta = torch.zeros(8, dtype=torch.int32)
        meta[:2] = torch.tensor([10, 100])
        meta[w0_check.META_DROPPED] = flags.pop(0)
        return ("m", "s", "x", "sel", _summary(meta))

    monkeypatch.setattr(w, "_step", step, raising=False)
    runner = SimpleNamespace(max_num_tokens=256, warmup_done=True)
    reps = []
    for n in (1, 2, 3):
        assert _route(w, flag=("serve", n, 64))[0] is True
        reps.append(w.take_report(runner).finish())
    assert [r.faults for r in reps] == [{}, {0: "dropped"}, {}]
    assert [r.seq for r in reps] == [1, 2, 3] and all(r.ran for r in reps)
    assert w.watch.overcap_steps == 1 and w.watch.disarmed is None


def test_serve_refused_without_the_overcap_and_rowfinite_outputs():
    spec, b = _double_spec(rev="abc", walk_snap="abc", serve_ok=True)
    outs = tuple(o for o in spec.outputs if o.role != "meta")
    bad, _ = _double_spec(rev="abc", walk_snap="abc", serve_ok=True, outputs=outs)
    with pytest.raises(RuntimeError, match="over-cap"):
        w0_step.check_spec(bad, b, 384, 16, "serve")
    # Shadow mode does not wait on them.
    assert w0_step.check_spec(bad, b, 384, 16, "shadow").name == "gdn"


def test_serve_needs_the_walk_at_the_engines_order():
    tpu7x = (0, 1, 6, 7, 2, 3, 4, 5)
    w0_step.check_walk_order("serve", tpu7x, tpu7x)
    w0_step.check_walk_order("shadow", None, tpu7x)
    with pytest.raises(RuntimeError, match="walk ran at mesh order"):
        w0_step.check_walk_order("serve", tuple(range(8)), tpu7x)
    with pytest.raises(RuntimeError, match="walk ran at mesh order None"):
        w0_step.check_walk_order("serve", None, tpu7x)


def test_placement_rank_at_its_mesh_index():
    tpu7x = (0, 1, 6, 7, 2, 3, 4, 5)
    w0_step.check_placement(tpu7x, 2, 4)
    w0_step.check_placement(tpu7x, 6, 2)
    with pytest.raises(RuntimeError, match="mesh index 2"):
        w0_step.check_placement(tpu7x, 2, 2)
    with pytest.raises(RuntimeError, match="mesh index None"):
        w0_step.check_placement(tpu7x, 2, None)


def test_region_bounds_by_name():
    regions = (("state", 0, 384), ("conv", 384, 400), ("log", 400, 414))
    assert w0_check.region_bounds(regions) == (
        w0_check.GDN_STATE_BOUND,
        w0_check.GDN_ROWS_BOUND,
        w0_check.GDN_ROWS_BOUND,
    )


# The paired KV class --------------------------------------------------------------


def test_paired_planes_and_the_kv_class():
    assert w0_interface.paired_planes(0) == (0, 1)
    assert w0_interface.paired_planes(1) == (2, 3)
    assert w0_interface.paired_planes(10) == (0, 1)
    cls = w0_interface.kv_span_class()
    assert (cls.name, cls.span_rows, cls.unit) == ("qsa_kv", 1, "planes")
    assert cls.regions == (
        ("even.K", 0, 1),
        ("even.V", 1, 2),
        ("odd.K", 2, 3),
        ("odd.V", 3, 4),
    )


def test_kv_spans_per_pair_in_request_order():
    kvrow = np.array([[5 * 512 + 3, 5 * 512 + 4, 9 * 512 + 0, 77], [1030, 2050, 0, 0]])
    pages, rows = w0_tables.kv_spans(kvrow, np.array([3, 2]), 512)
    assert pages.tolist() == [5, 5, 9, -1, 2, 4, -1, -1]
    assert rows.tolist() == [3, 4, 0, 0, 6, 2, 0, 0]
    with pytest.raises(ValueError, match="counts"):
        w0_tables.kv_spans(kvrow, np.array([3]), 512)
    # Compare's per-owner tables: every pair's rows stacked in one operand in
    # pair order, one count for every pair (the rank's new positions).
    src = w0_tables.KvSource("qsa_kvrow", "qsa_kvn", 2)
    host = {"qsa_kvrow": kvrow.reshape(-1), "qsa_kvn": np.array([2, 9])}
    p2, r2 = src.spans(host)
    assert p2.tolist() == [5, 5, -1, -1, 2, 4, -1, -1]
    assert r2.tolist() == [3, 4, 0, 0, 6, 2, 0, 0]


def test_owner_tables_in_the_programs_block_order():
    """Pair m is QSA ordinals 2m and 2m + 1, owner group g ordinals 8g on,
    the ring each layer's; the step's tables are read by kind in that order,
    padded to the kind's widest."""

    def attn(o, main=None, comp=None):
        return SimpleNamespace(
            prefix=f"model.layers.{3 + 4 * o}.self_attn",
            main_cache_name=main or f"pair{o // 2}",
            compressed_cache_name=comp or f"group{o // 8}",
        )

    attns = [attn(o) for o in range(12)]
    own = w0_tables.owner_tables(attns)
    assert own.pairs == tuple(f"pair{m}" for m in range(6))
    assert own.groups == ("group0", "group1")
    assert own.rings[11] == "model.layers.47.self_attn.raw_ring"
    # The metadata builder's form: [rows x width] flat, rows its seq_lens'.
    md = {
        n: _flat_md(torch.full((4, 3 + i % 2), i))
        for i, n in enumerate(own.pairs + own.groups + own.rings)
    }
    got = own.read(md)
    assert (
        got["pair_tables"].shape == (6, 4, 4) and got["pair_tables"].dtype == np.int32
    )
    assert got["pair_tables"][1, 0].tolist() == [1, 1, 1, 1]
    assert got["pair_tables"][0, 0].tolist() == [0, 0, 0, 0]
    assert got["key_tables"].shape == (2, 4, 4) and got["ring_tables"].shape[0] == 12
    assert got["ring_tables"][11, 2].tolist()[:3] == [19, 19, 19]
    # A raw ring's state slot is its row's entry 0 (Compare's engine_state
    # reads ring_tables[:, :live, 0]), at a row width of one or more.
    for width in (1, 32):
        for o, n in enumerate(own.rings):
            t = torch.zeros((4, width), dtype=torch.int32)
            t[:, 0] = torch.arange(4) + 10 * o
            md[n] = _flat_md(t)
        rings = own.read(md)["ring_tables"]
        assert rings.shape == (12, 4, width) and rings.dtype == np.int32
        assert rings[:, :3, 0].tolist()[11] == [110, 111, 112]
    md[own.rings[0]] = SimpleNamespace(
        block_tables=torch.zeros(10, dtype=torch.int32),
        seq_lens=torch.zeros(4, dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="is not 4 request rows"):
        own.read(md)
    bad = list(attns)
    bad[3] = attn(3, main="pair9")
    with pytest.raises(ValueError, match="pair 1: main owners"):
        w0_tables.owner_tables(bad)
    bad = list(attns)
    bad[9] = attn(9, comp="group0")
    with pytest.raises(ValueError, match="owner group 1"):
        w0_tables.owner_tables(bad)


def _flat_md(table: torch.Tensor) -> SimpleNamespace:
    """A group's forward-context metadata as the attention metadata builder
    lays it: the [rows, width] table flattened, ``seq_lens`` one a row."""
    rows = int(table.shape[0])
    return SimpleNamespace(
        block_tables=table.to(torch.int32).reshape(-1),
        seq_lens=torch.full((rows,), 16, dtype=torch.int32),
    )


def _warmup_step_spans(tables, live, ctx=16):
    """W0's KV and ring spans of a warm-up decode step from the owner tables:
    on DCP member 0 every request's window rows [ctx, ctx + W) of its pair
    pages (Compare's qsa_kvrow at 512-token pages), and every request's ring
    rows of every QSA layer (its ring table's entry 0)."""
    pt, rt = tables["pair_tables"], tables["ring_tables"]
    kvrow = np.stack(
        [
            [int(pt[m, j, 0]) * 512 + ctx + r for j in range(live) for r in range(W)]
            for m in range(pt.shape[0])
        ]
    )
    kv_pages, kv_rows = w0_tables.kv_spans(kvrow, np.full(pt.shape[0], live * W), 512)
    ring_pages = rt[:, :live, 0].reshape(-1).astype(np.int32)
    rings = ("rings", ring_pages, np.zeros_like(ring_pages), w0_tables.RING_ROWS)
    return kv_pages, kv_rows, rings


def test_owner_tables_read_the_warmup_step_flat_tables_by_request_row():
    """The 33-request warm-up decode step: every (owner, request) on a block of
    its own (_warmup_block_ids), each group's table flat at the builder's row
    widths (main KV 128, compressed keys 512, rings 32 at 128-token alignment)
    over 64 request rows. The read gives request j its own row, so W0's KV and
    ring spans share no row. Control: the flat tables read [entries, 1], as on
    a TPU run, hand request 0's row to the first 33 requests; requests 1-32
    land on page 0 and the same spans hold duplicate rows (ranks 0 and 4 name
    the KV spans first, the other ranks, with no KV rows, the rings)."""
    names = [f"model.layers.{3 + 4 * o}.self_attn" for o in range(12)]
    attns = [
        SimpleNamespace(
            prefix=n,
            main_cache_name=names[o // 2 * 2],
            compressed_cache_name=names[o // 8 * 8] + ".compressed_k",
        )
        for o, n in enumerate(names)
    ]
    own = w0_tables.owner_tables(attns)
    owners = own.pairs + own.groups + own.rings
    widths = [128] * len(own.pairs) + [512] * len(own.groups) + [32] * len(own.rings)
    live, rows = 33, 64
    md = {}
    for k, (n, width) in enumerate(zip(owners, widths)):
        t = torch.zeros((rows, width), dtype=torch.int32)
        t[:live, 0] = 1 + torch.arange(live) * len(owners) + k
        md[n] = _flat_md(t)
    got = own.read(md)
    for kind, names_k in (
        ("pair_tables", own.pairs),
        ("key_tables", own.groups),
        ("ring_tables", own.rings),
    ):
        for o, n in enumerate(names_k):
            k = owners.index(n)
            assert got[kind][o, :live, 0].tolist() == [
                1 + j * len(owners) + k for j in range(live)
            ]
    kv_pages, kv_rows, rings = _warmup_step_spans(got, live)
    none = np.zeros(0, np.int32)
    assert w0_step.disjoint_spans(none, kv_pages, kv_rows, [rings]) == ""
    assert w0_step.disjoint_spans(none, none, none, [rings]) == ""

    def entries_read(names_k):
        tabs = [
            md[n].block_tables.reshape(md[n].block_tables.shape[0], -1) for n in names_k
        ]
        return torch.stack(tabs).numpy()

    old = {
        "pair_tables": entries_read(own.pairs),
        "ring_tables": entries_read(own.rings),
    }
    assert old["pair_tables"][0, :live, 0].tolist() == [1] + [0] * (live - 1)
    kv_pages, kv_rows, rings = _warmup_step_spans(old, live)
    assert w0_step.disjoint_spans(none, kv_pages, kv_rows, [rings]) == (
        "792 KV spans hold duplicate rows"
    )
    assert w0_step.disjoint_spans(none, none, none, [rings]) == (
        "396 rings spans hold duplicate rows"
    )


def test_disjoint_spans():
    gdn = np.array([3, 7, -1, 9])
    assert (
        w0_step.disjoint_spans(gdn, np.array([20, 20, -1]), np.array([0, 1, 0])) == ""
    )
    assert "GDN" in w0_step.disjoint_spans(
        np.array([3, 3]), np.zeros(0, np.int32), np.zeros(0, np.int32)
    )
    assert "duplicate rows" in w0_step.disjoint_spans(
        gdn, np.array([20, 20]), np.array([4, 4])
    )
    assert "GDN page" in w0_step.disjoint_spans(gdn, np.array([7]), np.array([0]))
    # The key blocks (8 rows) and rings (3 rows) of the compressed-key class.
    none = np.zeros(0, np.int32)
    keys = ("keys", np.array([20, 21]), np.array([0, 8]), 8)
    assert w0_step.disjoint_spans(gdn, none, none, [keys]) == ""
    assert "duplicate rows" in w0_step.disjoint_spans(
        gdn, none, none, [("keys", np.array([20, 20]), np.array([0, 4]), 8)]
    )
    assert "share rows" in w0_step.disjoint_spans(
        gdn, np.array([20]), np.array([7]), [keys]
    )
    assert "a rings row lies on a GDN page" in w0_step.disjoint_spans(
        gdn, none, none, [("rings", np.array([9]), np.array([0]), 3)]
    )


def test_check_spec_takes_the_kv_class_only_with_a_source():
    spec, b = _double_spec()
    kv = w0_interface.kv_span_class()
    with_kv, _ = _double_spec(span_classes=spec.span_classes + (kv,))
    with pytest.raises(RuntimeError, match="qsa_kv"):
        w0_step.check_spec(with_kv, b, 384, 16, "shadow")
    src = w0_tables.KvSource("qsa_kvrow", "qsa_kvn", 6)
    assert w0_step.check_spec(with_kv, b, 384, 16, "shadow", src).name == "gdn"
    keys = w0_interface.SpanClass("qsa_keys", None, ())
    with_keys, _ = _double_spec(span_classes=spec.span_classes + (kv, keys))
    with pytest.raises(RuntimeError, match="qsa_keys"):
        w0_step.check_spec(with_keys, b, 384, 16, "shadow", src)
    ksrc = w0_tables.KeySource((), 12, 4)
    assert w0_step.check_spec(with_keys, b, 384, 16, "shadow", src, ksrc).name == "gdn"


def test_check_spec_refuses_an_in_place_operand_no_save_class_restores():
    """Ruling 141 L670: a module writing an operand in place that no shadow
    save class restores is refused (an extra pool operand, an expert, the
    static pack, an unstated derived write set); its scratch and per-step
    tables pass."""
    import dataclasses

    spec, b = _double_spec()
    gdn = dataclasses.replace(spec.span_classes[0], operand="gdn_pool")
    ok = dataclasses.replace(
        spec,
        span_classes=(gdn,),
        in_place=(
            ("gdn_pool", "pool"),
            ("qsai_tcflag", "scratch"),
            ("qsa_req", "table:step"),
        ),
    )
    assert w0_step.check_spec(ok, b, 384, 16, "shadow").name == "gdn"
    for extra, match in (
        (("dqsa_pool", "pool"), "dqsa_pool .a pool operand of no save class"),
        (("w13:t0#0", "expert"), r"w13:t0#0 \(expert\)"),
        (("serve:static", "table:static"), r"serve:static \(table:static\)"),
    ):
        bad = dataclasses.replace(ok, in_place=ok.in_place + (extra,))
        with pytest.raises(RuntimeError, match=match):
            w0_step.check_spec(bad, b, 384, 16, "shadow")
    none = dataclasses.replace(ok, in_place=None)
    with pytest.raises(RuntimeError, match="states no derived write set"):
        w0_step.check_spec(none, b, 384, 16, "shadow")


def test_qsa_constants_one_scale_pair_and_one_rotary_table():
    rope = (
        torch.arange(12 * 128, dtype=torch.float32).reshape(12, 128).to(torch.bfloat16)
    )

    def attn(k=1.0, cache=rope):
        return SimpleNamespace(_k_scale_float=k, _v_scale_float=1.0, rope_cache=cache)

    scales, rows = w0_tables.qsa_constants([attn(), attn()], 64)
    assert scales == (1.0, 1.0) and rows.shape == (12, 64) and rows.dtype == np.float32
    assert rows[1, :2].tolist() == [128.0, 129.0]
    with pytest.raises(ValueError, match="KV scales"):
        w0_tables.qsa_constants([attn(), attn(k=0.5)], 64)
    with pytest.raises(ValueError, match="rotary tables differ"):
        w0_tables.qsa_constants([attn(), attn(cache=rope * 2)], 64)


def test_key_source_spans_from_both_table_sets():
    """Compare's rule (qsa_index ``_completed`` / ``ckey_page``, qsa_dcpwrites
    ``owner_unit`` / ``ring_src``): each request's rings, every layer; and a
    completed group the member owns, each layer's key block in its owner
    group's page."""
    R = w0_tables.REQ_WORDS
    layers, cap = 12, 2

    def tables(member, reqs, ctab0, ctab1, ring0):
        scal = np.zeros(8, np.int32)
        scal[w0_tables.S_RANK], scal[w0_tables.S_NREQ] = member, len(reqs)
        req = np.zeros(cap * R, np.int32)
        for q, (ctx, new, base) in enumerate(reqs):
            req[R * q + w0_tables.R_CTX] = ctx
            req[R * q + w0_tables.R_NEW] = new
            req[R * q + w0_tables.R_CTAB] = base
        ctab = np.concatenate([ctab0, ctab1]).astype(np.int32)
        rtab = (ring0 + np.arange(layers * cap)).astype(np.int32)
        return scal, req, ctab, rtab

    # Own set, member 1 of 4: request 0 at context 1533 completes group
    # 1535 // 4 = 383, unit 2, member 2: not owned; request 1 at context 516
    # completes group 129 (positions 516-519), unit 1, member 1: owned index 1,
    # page entry 2 + 0, rows 64 s + 0.
    own = tables(1, [(1533, 4, 0), (516, 4, 2)], [7, 8, 70, 80], [9, 10, 90, 99], 200)
    # Other shards' set, member 1: request 0 at context 4608 completes group
    # 1152 (positions 4608-4611): unit 9, member 1, owned index 2 * 128 = 256:
    # entry 2 past R_CTAB 1, row (256 % 128) // 16 * 8 = 0.
    other = tables(1, [(4608, 4, 1)], [5, 6, 7, 8], [15, 16, 17, 18], 300)
    host = {}
    for p, t in (("", own), ("w", other)):
        for n, a in zip(("scal", "req", "ctab", "rtab"), t):
            host[f"qsai_{p}{n}"] = a
    sets = tuple(
        w0_tables.KeyTables(
            f"qsai_{p}scal", f"qsai_{p}req", f"qsai_{p}ctab", f"qsai_{p}rtab"
        )
        for p in ("", "w")
    )
    src = w0_tables.KeySource(sets, layers, 4)
    (kp_, kr, kl), (rp, rr, rl) = src.spans(host)
    assert src.capacity({n: a.shape for n, a in host.items()}) == 2 * cap * layers
    assert kp_.shape == rp.shape == (2 * cap * layers,)
    used = kp_ >= 0
    # Own request 1 (entry 2 + 1 // 128 = 2): group 0 page ctab0[2] = 70 for
    # layers 0-7, group 1 page ctab1[2] = 90 for layers 8-11; the other set's
    # request: entry 1 + 2 = 3, pages 8 and 18.
    assert kp_[used].tolist() == [70] * 8 + [90] * 4 + [8] * 8 + [18] * 4
    assert kr[used].tolist() == 2 * (
        [64 * s for s in range(8)] + [64 * s for s in range(4)]
    )
    assert kl[used].tolist() == 2 * list(range(12)) and (kl[~used] == -1).all()
    assert rl[rp >= 0].tolist() == 3 * list(range(12))
    # Rings: own requests 0 and 1, then the other set's request 0, every layer:
    # layer o's page of request q at word cap o + q of the set's rtab.
    want = [200 + cap * o + q for q in range(2) for o in range(layers)]
    want += [300 + cap * o for o in range(layers)]
    assert rp[rp >= 0].tolist() == want and not rr.any()


def _pad_tables(layers, cap, member, reqs, rtab):
    """One table set: ``reqs`` (context, new, R_CTAB) in slots 0.., ``cap``
    slots, ``rtab`` [layers, cap]."""
    R = w0_tables.REQ_WORDS
    scal = np.zeros(8, np.int32)
    scal[w0_tables.S_RANK], scal[w0_tables.S_NREQ] = member, len(reqs)
    req = np.zeros(cap * R, np.int32)
    for q, (ctx, new, base) in enumerate(reqs):
        req[R * q + w0_tables.R_CTX] = ctx
        req[R * q + w0_tables.R_NEW] = new
        req[R * q + w0_tables.R_CTAB] = base
    ctab = np.arange(2 * 4, dtype=np.int32) + 500
    return scal, req, ctab, np.asarray(rtab, np.int32).reshape(-1)


def _pad_source(layers, own, other):
    host = {}
    for p, t in (("", own), ("w", other)):
        for n, a in zip(("scal", "req", "ctab", "rtab"), t):
            host[f"qsai_{p}{n}"] = a
    sets = tuple(
        w0_tables.KeyTables(
            f"qsai_{p}scal", f"qsai_{p}req", f"qsai_{p}ctab", f"qsai_{p}rtab"
        )
        for p in ("", "w")
    )
    return w0_tables.KeySource(sets, layers, 4), host


def test_pad_slots_lay_no_span():
    """Flash Ruling 210 L971: no key writes through a pad slot (a slot with no
    new rows; 87d7d0dd wrote its rings onto page 0 and is retired), so a pad
    lays no span: the other-shard set at a shard with one request and three
    pads gives the live rings alone, nothing on page 0, and the disjoint check
    passes. A key that writes a pad's ring writes outside the saved set, and
    gate 4's page-0 read refuses the step (test_w0_shadow.py)."""
    layers, cap = 12, 4
    live_ring = [[300 + cap * o] + [0] * (cap - 1) for o in range(layers)]
    own = _pad_tables(
        layers,
        cap,
        1,
        [(100, 4, 0), (200, 4, 0)],
        [[200 + cap * o + q for q in range(cap)] for o in range(layers)],
    )
    other = _pad_tables(
        layers, cap, 1, [(104, 4, 0)] + [(0, 0, 0)] * (cap - 1), live_ring
    )
    src, host = _pad_source(layers, own, other)
    (kp_, kr, kl), (rp, rr, rl) = src.spans(host)
    used = rp >= 0
    live = [200 + cap * o + q for q in range(2) for o in range(layers)]
    live += [300 + cap * o for o in range(layers)]
    assert rp[used].tolist() == live and 0 not in rp[used].tolist()
    assert rl[used].tolist() == 3 * list(range(layers)) and not rr.any()
    assert (kl[kp_ >= 0] >= 0).all()
    more = [
        ("keys", kp_, kr, w0_tables.KEY_BLOCK_ROWS),
        ("rings", rp, rr, w0_tables.RING_ROWS),
    ]
    empty = np.zeros(0, np.int32)
    assert w0_step.disjoint_spans(empty, empty, empty, more) == ""


def test_plane_verdict_bounds_code_steps_and_nan():
    stats = np.zeros((8, 128), np.float32)
    stats[0, 0:3] = [1, 3, 0]  # even.K: one code step, within the bound
    names = ["even.K", "even.V", "odd.K", "odd.V"]
    base = dict(
        mixed=(np.ones((4, 2)), np.ones((4, 2))),
        streams=(np.ones((4, 2)), np.ones((4, 2))),
        top1=(np.zeros(4), np.zeros(4)),
        sink=(np.full((4, 3), -1), np.full((4, 3), -1)),
        written=[],
        live_rows=4,
        ctx=[10] * 4,
        sink_lens=[10] * 4,
        sink_ratio=4,
    )
    stats[0, 3] = 3
    planes = [("qsa_kv", stats, 2, names, 256)]
    v = w0_check.shadow_verdict(**base, planes=planes)
    e = v.metrics["written_qsa_kv"][0]
    assert v.passed and e["unequal_bytes"] == 3
    assert e["one_step_share"] == pytest.approx(3 / 512)
    stats[1, 8:11] = [2, 1, 0]  # odd.K two steps off
    v = w0_check.shadow_verdict(**base, planes=planes)
    assert not v.passed and "odd.K: 2 code steps" in v.reasons[0]
    stats[1, 8:11] = [0, 0, 0]
    stats[1, 12:15] = [0, 0, 1]  # a NaN byte
    v = w0_check.shadow_verdict(**base, planes=planes)
    assert not v.passed and "1 NaN" in v.reasons[0]
    # A quarter of a plane's bytes one code off passes, more fails.
    stats[1, 12:15] = [0, 0, 0]
    stats[0, 4:8] = [1, 128, 0, 128]
    v = w0_check.shadow_verdict(**base, planes=planes)
    assert v.passed  # 128 of 512 bytes
    stats[1, 4:8] = [1, 1, 0, 1]
    v = w0_check.shadow_verdict(**base, planes=planes)
    assert not v.passed and "even.V: 0.252 of its bytes one code off" in v.reasons[0]


# Operands and outputs by role ---------------------------------------------------


def test_binding_takes_the_engine_sink_rows_and_pool_pages():
    w = _w0()
    w.sink_owner = SimpleNamespace(compress_ratio=4, token_topk=2048)
    w.sink = torch.full((257, 2051), -1, dtype=torch.int32)
    w.pool = torch.empty((10, 512, 1, 4, 256), dtype=torch.float8_e4m3fn)
    w.tp = SimpleNamespace(world_size=8)
    types = ["linear_attention"] * 3 + ["full_attention"]
    runner = SimpleNamespace(
        max_num_tokens=256,
        max_num_reqs=64,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                hc_count=4,
                num_hidden_layers=4,
                layer_types=types + ["mtp"],
            )
        ),
    )
    b = w._binding(runner)
    assert (b.rows, b.requests, b.window, b.tp) == (256, 64, W, 8)
    assert (b.sink_rows, b.sink_width) == (257, 2051)
    assert b.pool_pages == 10 and b.pool_shape == (10, 512, 1, 4, 256)
    assert b.layer_types == tuple(types)


def test_program_args_bind_each_role_in_the_call_form():
    slot = w0_interface.OperandSlot
    dev, host = w0_interface.FILL_DEVICE, w0_interface.FILL_HOST
    i32 = torch.int32
    spec = SimpleNamespace(
        operands=(
            slot("in.streams", "streams", (), None),
            slot("pool", "pool", (), None),
            slot("serve:static", "static", (), None),
            slot("gdn_nreq", "table", (2,), i32, dev),
            slot("gdn_page", "table", (8,), i32, dev),
            slot("qsa_req", "table", (4,), i32, host),
            slot("qsa_trq", "step", (4, 2), torch.float32, host),
            slot("norm", "weight", (), None),
            slot("w13:t0#0", "expert", (), None),
            slot("res.hcA", "scratch", (), None),
            slot("plant:t0", "plant", (), None),
            slot("zero", "zero", (), None),
        )
    )
    pool = torch.zeros(2)
    ops = SimpleNamespace(
        pools={"pool": pool},
        static={"serve:static": "S"},
        experts={"w13:t0#0": "E"},
        scratch={"res.hcA": "R"},
        fixed={"plant:t0": "PL", "zero": "Z"},
    )
    tables = {
        "gdn_nreq": torch.tensor([3], dtype=i32),
        "gdn_page": torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=i32),
    }
    host_ops = {"qsa_req": "HQ", "qsa_trq": "HT"}
    args = w0_step.program_args(
        spec,
        rows={"streams": "X"},
        tables=tables,
        host=host_ops,
        weights={"norm": "N"},
        ops=ops,
    )
    assert args[0] == "X" and args[1] is pool and args[2] == "S"
    # Device tables flattened (layer-major) and padded to their operands.
    assert args[3].tolist() == [3, 0]
    assert args[4].tolist() == [1, 2, 3, 4, 5, 6, 0, 0]
    assert args[5:] == ["HQ", "HT", "N", "E", "R", "PL", "Z"]
    with pytest.raises(KeyError, match="not filled"):
        w0_step.program_args(
            spec,
            rows={"streams": "X"},
            tables={"gdn_nreq": tables["gdn_nreq"]},
            host=host_ops,
            weights={"norm": "N"},
            ops=ops,
        )


def test_outputs_by_role_in_the_declared_order():
    out = w0_interface.OutputSlot
    spec = SimpleNamespace(
        outputs=(
            out("out.streams", (), None, "out_streams"),
            out("done", (), None),
            out("out.mixed", (), None, "out_mixed"),
            out("qsa.sink", (), None, "sink"),
            out("digest", (), None),
        )
    )
    got = w0_step.outputs_by_role(spec, ["s", "d", "m", "k", "g"])
    assert got == {
        "out_streams": "s",
        "out_mixed": "m",
        "sink": "k",
        "word": ["d", "g"],
        "others": ["d", "g"],
    }
    with pytest.raises(RuntimeError, match="returned 4 outputs"):
        w0_step.outputs_by_role(spec, ["s", "d", "m", "k"])


# Schedule ---------------------------------------------------------------------------


def test_schedule_first_64_then_every_512_and_the_plant():
    s = Schedule()
    shadow = [k for k in range(2000) if s.shadow(k)]
    assert shadow[:64] == list(range(64))
    assert shadow[64:] == [512, 1024, 1536]
    assert Schedule().planted(1) is None
    p = Schedule(plant=3)
    assert [p.planted(i) for i in range(1, 9)] == [
        None,
        None,
        "operand",
        "table",
        "address",
        "stale",
        None,
        None,
    ]
    assert [n for n in range(1, 1100) if s.readback_due(n)] == [512, 1024]


# Table fill ---------------------------------------------------------------------------


def test_fill_masks_pads_by_the_live_count_only():
    req, lg = 8, 3
    live = 5
    valid = torch.zeros(req * W, dtype=torch.bool)
    valid[: live * W] = True
    # Pad entries hold stale ids and -1: never handed to the program.
    idx = [
        torch.tensor(
            [
                10 + 8 * layer + s if s < live else (-1 if s % 2 else 99)
                for s in range(req)
            ]
        )
        for layer in range(lg)
    ]
    read = torch.arange(200, dtype=torch.int32) % 3
    ctx = torch.tensor([7, 8, 9, 10, 11, 500, 600, 700])
    pos = torch.arange(req * W)
    t = w0_tables.fill_tables(
        gdn_state_indices=idx,
        read_offsets=read,
        context_lens=ctx,
        positions=pos,
        valid_tokens=valid,
        window=W,
        requests=req,
    )
    assert t["live"].tolist() == [live]
    pages = t["gdn_page"].numpy()
    assert pages.shape == (lg, req)
    assert (pages[:, live:] == 0).all()
    assert pages[1, 2] == 10 + 8 + 2
    want_read = read.numpy()[pages] * (np.arange(req) < live)
    assert np.array_equal(t["gdn_read"].numpy(), want_read)
    assert np.array_equal(t["gdn_unf"].numpy(), want_read[0])
    assert t["ctx"].tolist() == [7, 8, 9, 10, 11, 0, 0, 0]
    assert t["positions"].dtype == torch.int32
    # Compare's GDN count tables at rpt 1, period 1.
    assert t["gdn_nreq"].tolist() == [live] and t["gdn_req0"].tolist() == [0]
    assert t["gdn_ntiles"].tolist() == [live]
    with pytest.raises(KeyError, match="qsa_req"):
        w0_tables.ordered(t, ("gdn_page", "qsa_req"))


def _gdn_fill_ref(live, pages, unf, *, rpt, period, req_cap):
    """Compare's step_serve.gdn_fill on numpy (its rule, copied for the
    test; the tree does not import Compare's code)."""
    keep = np.arange(req_cap) < live
    pg = np.where(keep[None, :], pages[:, :req_cap], 0)
    u = np.where(keep, unf[:req_cap], 0)
    tiles = (live + rpt - 1) // rpt
    ntiles = (tiles + period - 1) // period * period
    return {
        "gdn_ntiles": [ntiles],
        "gdn_req0": [0],
        "gdn_nreq": [live],
        "gdn_unf": u,
        "gdn_page": pg.reshape(-1),
    }


@pytest.mark.parametrize("live", [0, 1, 3, 7, 8])
def test_fill_gives_compares_gdn_tables_at_their_operand_lengths(live):
    """The engine fill against Compare's gdn_fill rule at rpt 2, period 4,
    with stale ids past the live count; each table flattened and padded to
    its operand's length as the call takes it (gdn_page layer-major)."""
    req, lg, rpt, period = 8, 3, 2, 4
    rng = np.random.default_rng(live)
    pages = rng.integers(1, 500, size=(lg, req)).astype(np.int32)
    read = rng.integers(0, W, size=600).astype(np.int32)
    valid = torch.zeros(req * W, dtype=torch.bool)
    valid[: live * W] = True
    t = w0_tables.fill_tables(
        gdn_state_indices=[torch.from_numpy(pages[i]) for i in range(lg)],
        read_offsets=torch.from_numpy(read),
        context_lens=torch.full((req,), 50),
        positions=torch.arange(req * W),
        valid_tokens=valid,
        window=W,
        requests=req,
        rpt=rpt,
        period=period,
    )
    unf = read[pages[0]]
    want = _gdn_fill_ref(live, pages, unf, rpt=rpt, period=period, req_cap=req)
    lengths = {
        "gdn_ntiles": 2,
        "gdn_req0": 2,
        "gdn_nreq": 2,
        "gdn_unf": req,
        "gdn_page": lg * req,
    }
    for name, n in lengths.items():
        got = w0_tables.fit(t[name], n).numpy()
        w = np.asarray(want[name], np.int32)
        assert got.shape == (n,)
        assert np.array_equal(got[: w.size], w) and not got[w.size :].any(), name
    with pytest.raises(ValueError, match="entries"):
        w0_tables.fit(t["gdn_page"], 5)


def test_host_pack_round_trips_and_refuses_off_shape_arrays():
    from vllm_torchtpu.runner import w0_interface as wi

    slots = (
        wi.OperandSlot("qsa_req", "table", (5,), torch.int32, wi.FILL_HOST),
        wi.OperandSlot("qsa_trq", "step", (3, 4), torch.float32, wi.FILL_HOST),
    )
    hp = w0_tables.HostPack(slots)
    assert [e[1] for e in hp.entries] == [0, 128] and hp.words == 256
    req = np.array([1, -2, 3, 4, 5], np.int32)
    trq = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    flat = hp.pack({"qsa_req": req, "qsa_trq": trq})
    assert flat.dtype == np.int32 and flat.shape == (256,)
    got = hp.unpack(torch.from_numpy(flat))
    assert got["qsa_req"].tolist() == req.tolist()
    assert got["qsa_trq"].dtype == torch.float32
    assert np.array_equal(got["qsa_trq"].numpy(), trq)
    with pytest.raises(ValueError, match="takes"):
        hp.pack({"qsa_req": req, "qsa_trq": trq.astype(np.float64)})
    with pytest.raises(ValueError, match="gave"):
        hp.pack({"qsa_req": req})
    # unpack is traced inside the step model, captured fullgraph (resource gate
    # B a TPU run: a numpy product in it broke the capture).
    traced = torch.compile(hp.unpack, fullgraph=True, backend="eager")
    got = traced(torch.from_numpy(flat))
    assert got["qsa_req"].tolist() == req.tolist()
    assert np.array_equal(got["qsa_trq"].numpy(), trq)


def _plant(kind, req=0, layer=0, other=0):
    return torch.tensor([kind, req, layer, other], dtype=torch.int32)


def test_entry_rows_zero_pads_and_plant_one_row():
    x = torch.arange(1, 8 * 3 + 1, dtype=torch.float32).reshape(8, 3)
    live = torch.tensor([1], dtype=torch.int32)
    out = w0_tables.entry_rows(x, live, 4, _plant(w0_tables.PLANT_NONE))
    assert torch.equal(out[:4], x[:4]) and not out[4:].any()
    live2 = torch.tensor([2], dtype=torch.int32)
    planted = w0_tables.entry_rows(x, live2, 4, _plant(w0_tables.PLANT_OPERAND, req=1))
    assert torch.equal(planted[4], -x[4])
    assert torch.equal(planted[:4], x[:4]) and torch.equal(planted[5:], x[5:])
    # Another kind leaves the rows alone.
    other = w0_tables.entry_rows(x, live2, 4, _plant(w0_tables.PLANT_TABLE, req=1))
    assert torch.equal(other, x)


def _tables():
    page = torch.tensor([[10, 11, 12, 0], [20, 21, 22, 0]], dtype=torch.int32)
    read = torch.tensor([[1, 3, 0, 0], [1, 3, 0, 0]], dtype=torch.int32)
    return {
        "gdn_page": page,
        "gdn_read": read,
        "gdn_unf": read[0],
        "live": torch.tensor([3]),
    }


def test_plant_tables_changes_one_entry_per_kind():
    t = _tables()
    same = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_NONE), 4)
    for k in ("gdn_page", "gdn_read", "gdn_unf"):
        assert torch.equal(same[k], t[k])
    tab = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_TABLE, req=1), 4)
    assert tab["gdn_unf"].tolist() == [1, 0, 0, 0]  # (3 + 1) % 4
    assert tab["gdn_read"][:, 1].tolist() == [0, 0]
    assert torch.equal(tab["gdn_page"], t["gdn_page"])
    adr = w0_tables.plant_tables(
        t, _plant(w0_tables.PLANT_ADDRESS, req=0, layer=1, other=2), 4
    )
    want = t["gdn_page"].clone()
    want[1, 0] = 22
    assert torch.equal(adr["gdn_page"], want)
    assert torch.equal(adr["gdn_unf"], t["gdn_unf"])
    op = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_OPERAND), 4)
    assert torch.equal(op["gdn_page"], t["gdn_page"]) and torch.equal(
        op["gdn_unf"], t["gdn_unf"]
    )


def test_plant_tables_traces_in_one_graph():
    """The step model is captured fullgraph (resource gate B a TPU run:
    indexing the page table by the 0-d plant[3] read its value on the host,
    "Could not extract specialized integer from data-dependent expression");
    every plant kind traces and gives the eager result."""
    t = _tables()
    fn = torch.compile(
        lambda page, read, plant: w0_tables.plant_tables(
            {"gdn_page": page, "gdn_read": read}, plant, 4
        ),
        fullgraph=True,
        backend="eager",
    )
    for kind in (w0_tables.PLANT_NONE, w0_tables.PLANT_ADDRESS, w0_tables.PLANT_TABLE):
        plant = _plant(kind, req=0, layer=1, other=2)
        got = fn(t["gdn_page"], t["gdn_read"], plant)
        want = w0_tables.plant_tables(t, plant, 4)
        for k in ("gdn_page", "gdn_read", "gdn_unf"):
            assert torch.equal(got[k], want[k]), (kind, k)


def _zero_d_integer_arithmetic(fn, *args) -> list[str]:
    """The aten arithmetic calls in ``fn``'s graph whose result is a 0-d
    integer tensor."""
    from torch.fx.experimental.proxy_tensor import make_fx

    arith = {"add", "sub", "rsub", "mul", "floor_divide", "div", "remainder", "fmod"}
    found = []
    for n in make_fx(fn)(*args).graph.nodes:
        v = n.meta.get("val")
        if (
            n.op == "call_function"
            and str(n.target).split(".")[1] in arith
            and isinstance(v, torch.Tensor)
            and v.dim() == 0
            and not v.dtype.is_floating_point
            and v.dtype != torch.bool
        ):
            found.append(str(n.target))
    return found


def test_step_tables_have_no_zero_d_integer_arithmetic():
    """torch_tpu lowers integer arithmetic between a 0-d tensor and a Python
    number to i64 while torch types the result int32 (resource gate B
    a TPU run: gdn_ntiles, derived from the live count, reached the program
    call as tensor<2xi64>, "'func.call' op operand type mismatch", and the
    traversal's inliner failed). The device fill, the plants and the entry
    rows have none; the check flags a planted one."""

    def step(valid, pages, read, ctx, pos, plant, x):
        t = w0_tables.fill_tables(
            gdn_state_indices=[pages, pages],
            read_offsets=read,
            context_lens=ctx,
            positions=pos,
            valid_tokens=valid,
            window=4,
            requests=8,
            rpt=8,
            period=2,
        )
        t = w0_tables.plant_tables(t, plant, 4)
        rows = w0_tables.entry_rows(x, t["live"], 4, plant)
        return [w0_tables.fit(v, max(2, v.numel())) for v in t.values()] + [rows]

    args = (
        torch.ones(32, dtype=torch.bool),
        torch.arange(8, dtype=torch.int32),
        torch.zeros(16, dtype=torch.int32),
        torch.full((8,), 50, dtype=torch.int32),
        torch.arange(32, dtype=torch.int64),
        _plant(w0_tables.PLANT_OPERAND, req=1, layer=1, other=2),
        torch.ones(32, 6, dtype=torch.bfloat16),
    )
    assert _zero_d_integer_arithmetic(step, *args) == []
    got = step(*args)
    assert got[0].tolist() == [8, 0]  # live
    assert got[-1][4].tolist() == [-1.0] * 6  # request 1's first row negated

    def planted(valid):
        return (valid.to(torch.int32).sum(dtype=torch.int32) // 4).reshape(1)

    assert _zero_d_integer_arithmetic(planted, args[0])


def test_check_operands_names_each_operand_unlike_the_signature():
    """An operand whose dtype or static dimension differs from the program's
    signature is refused by name; a symbolic dimension is not compared, and
    an expert the entry reshapes is compared by leading dimension and
    element count."""
    S = w0_interface.OperandSlot
    spec = SimpleNamespace(
        operands=(
            S("gdn_ntiles", "table", (2,), torch.int32),
            S("in.streams", "rows", (8, 4), torch.bfloat16),
            S("w1", "expert", (), None),
            S("w2", "expert", (), None),
        )
    )
    shapes = {"w1": ((2, 6), "float32"), "w2": ((2, 3, 2), "float32")}
    program = SimpleNamespace(
        spec=spec, reshapes={"w2": (2, 3, 2)}, kernel_shape=lambda o: shapes[o.name]
    )
    good = [
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(8, 4, dtype=torch.bfloat16),
        torch.zeros(2, 6),
        torch.zeros(2, 6),
    ]
    w0_step.check_operands(program, good)
    bad = list(good)
    bad[0] = torch.zeros(2, dtype=torch.int64)
    bad[3] = torch.zeros(2, 5)
    with pytest.raises(RuntimeError) as e:
        w0_step.check_operands(program, bad)
    msg = str(e.value)
    assert "2 operands" in msg and "gdn_ntiles (table)" in msg and "w2 (expert)" in msg
    assert "in.streams" not in msg
    with pytest.raises(RuntimeError, match="3 operands for the program's 4"):
        w0_step.check_operands(program, good[:3])

    # The rows' leading dimension is symbolic in the step model's capture.
    def call(streams):
        w0_step.check_operands(program, [good[0], streams, good[2], good[3]])
        return streams + 1

    fn = torch.compile(call, fullgraph=True, backend="eager", dynamic=True)
    assert fn(torch.zeros(8, 4, dtype=torch.bfloat16)).shape == (8, 4)


def test_gdn_spans_and_untouched_sample():
    pages = torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int32)
    assert w0_step.gdn_spans(pages, torch.tensor([2])).tolist() == [5, 6, -1, 8, 9, -1]
    table = torch.arange(100, 100 + 3 * 6, dtype=torch.int32)  # [3 requests, 6 entries]
    ctx = torch.tensor([2048 * 3 + 5, 100, 2048 * 2], dtype=torch.int32)
    got = w0_step.untouched_sample(
        table, ctx, torch.tensor([2]), requests=3, entry_tokens=2048, k=5
    ).tolist()
    assert got[0] == 0
    # Only request 0's entries 0-2 are wholly past (request 1 has none, 2 is a pad).
    assert sorted(p for p in got[1:] if p >= 0) == [100, 101, 102]
    assert got[1:].count(-1) == 2


def test_mesh_layout_from_the_device_objects():
    """Flash Ruling 144 L687: the layout line read from the mesh's devices
    (each mesh index's rank, device id, coordinates and core); a stored
    bench layout's rank-to-device difference is reported, not refused."""
    coords = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)]
    coords += [(0, 1, 0), (0, 1, 0), (1, 1, 0), (1, 1, 0)]
    devices = [
        SimpleNamespace(id=d, coords=coords[d], core_on_chip=d % 2) for d in range(8)
    ]
    mesh = SimpleNamespace(devices=np.array(devices, dtype=object))
    order = (0, 1, 6, 7, 2, 3, 4, 5)
    rows = w0_step.mesh_layout(mesh, order)
    assert rows[2] == {
        "mesh_index": 2,
        "rank": 6,
        "device_id": 2,
        "coords": [1, 0, 0],
        "core": 0,
    }
    # The engine's placement: rank r on device [0, 1, 4, 5, 6, 7, 2, 3][r],
    # the mesh in ascending device id.
    on = {r["rank"]: r["device_id"] for r in rows}
    assert [on[r] for r in range(8)] == [0, 1, 4, 5, 6, 7, 2, 3]
    assert [r["device_id"] for r in rows] == list(range(8))
    line = w0_step.layout_line(rows)
    assert line.startswith("m0 rank 0 device 0 coords (0, 0, 0) core 0; m1 rank 1")
    assert "m6 rank 4 device 6 coords (1, 1, 0) core 0" in line
    assert w0_step.layout_differences(rows, [dict(r) for r in rows]) == []
    assert w0_step.layout_differences(rows, None) == [
        "the stored module records no layout"
    ]
    # A bench that put rank r at mesh index r on device r.
    bench = [dict(r, rank=r["mesh_index"]) for r in rows]
    diff = w0_step.layout_differences(rows, bench)
    assert diff[0].startswith(
        "rank-to-device differs: rank 2 on device 4 live, 2 stored"
    )
    assert diff[1] == (
        "rank at each mesh index [0, 1, 6, 7, 2, 3, 4, 5] live, "
        "[0, 1, 2, 3, 4, 5, 6, 7] stored"
    )
    bare = SimpleNamespace(devices=np.array([SimpleNamespace(id=0)], dtype=object))
    assert w0_step.layout_line(w0_step.mesh_layout(bare, (0,))) == (
        "m0 rank 0 device 0 coords unavailable core unavailable"
    )


def test_warmup_refuses_when_no_program_step_ran(monkeypatch):
    """The runner's spec warm-up logs a failed batch and goes on (resource
    gate B a TPU run: every shadow step raised in the host builder and the
    warm-up counted only stock steps); W0's warm-up then refuses to leave the
    program armed with nothing compiled."""
    import contextlib
    import sys

    tr = SimpleNamespace(
        _warmup_sampling_kwargs=lambda head: [{}],
        _suspend_kv_transfer_group=contextlib.nullcontext,
        _spec_warmup_steps=lambda runner: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.tpu_runner", tr)
    import vllm_torchtpu.runner as runner_pkg

    monkeypatch.setattr(runner_pkg, "tpu_runner", tr, raising=False)
    w = _w0("shadow")
    w.program = SimpleNamespace(reset_flags=())
    hashed = []
    w.log_hash = lambda: hashed.append(1)
    batches = []

    def batch(r, small, short, **kw):
        batches.append(r)
        w._count("warmup", "stock:not_shadow" if r % 2 else "stock:mixed")

    runner = SimpleNamespace(
        _shard_head_owner=None,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        max_num_reqs=4,
        num_tokens_paddings=[16, 256],
        _warmup_spec_batch=batch,
        device=torch.device("cpu"),
    )
    # Flash Ruling 193 L902: the refusal disarms W0 and stock serves; under
    # strict it raises.
    w.warmup(runner)
    assert batches == [3, 4] and w.refusals == {"warmup_no_step": 1}
    assert w.watch.disarmed.startswith(
        "VLLM_TPU_W0: the warm-up ran no W0 program step"
    )
    w = _w0("shadow", Schedule(strict=1))
    w.program = SimpleNamespace(reset_flags=())
    w.log_hash = lambda: hashed.append(1)
    hashed.clear()
    with pytest.raises(
        RuntimeError, match="strict, refusal warmup_no_step: .*ran no W0"
    ):
        w.warmup(runner)
    assert hashed == []
    w = _w0("shadow")
    w.program = SimpleNamespace(reset_flags=())
    w.log_hash = lambda: hashed.append(1)

    def ok(r, small, short, **kw):
        w._count("warmup", "shadow" if r % 2 else "stock:not_shadow")

    runner._warmup_spec_batch = ok
    w.warmup(runner)
    assert hashed == [1] and w.watch.disarmed is None


def test_counts_line_keeps_warmup_shadow_steps_apart(monkeypatch):
    """Ruling 163 L782: the warm-up's shadow steps (compare not read) are
    counted apart from the serving ones, whose first is the first compare that
    counts."""
    w = _w0("shadow")
    w.counts["warmup"] = {"shadow": 16, "stock:not_shadow": 16}
    w.counts["serving"] = {"shadow": 2}
    w.shadows, w.verdicts = 2, [(1, True, None), (2, False, None)]
    w.tp = SimpleNamespace(rank_in_group=0, world_size=8)
    lines = []
    monkeypatch.setattr(
        w0_step.logger, "info", lambda fmt, *a: lines.append(fmt % a), raising=False
    )
    w.log_counts("exit")
    line, inputs = lines
    assert "shadow steps 2 (fail 1, plant missed 0; the serving ones" in line
    assert "warm-up shadow steps 16 apart, their compare not read" in line
    # The standing readout of the shadow steps' inputs (Flash Ruling 210 L968).
    assert inputs == (
        "q38 W0 INPUTS (exit): gate 3 requests warmup (planted steps not counted): "
        "judged and equal 0, judged and different 0, inputs invalid 0, both "
        "non-finite 0; gate 3 requests serving (planted steps not counted): judged "
        "and equal 0, judged and different 0, inputs invalid 0, both non-finite 0; "
        "warmup: 0 shadow steps not judged (no request left to compare), 0 judged "
        "with requests left out, 0 live rows with a non-finite entry stream; "
        "serving: 0 shadow steps not judged (no request left to compare), 0 judged "
        "with requests left out, 0 live rows with a non-finite entry stream; "
        "serving requests left out none; serving requests both non-finite none"
    )


def test_reset_flags_from_the_sidecar_and_the_arm_check():
    """Flash Ruling 167 L798: protocol-reset flags (operand, bad start value)
    are zeros at bind; the program is not armed while one holds its bad value."""
    from vllm_torchtpu.runner import w0_program

    assert w0_program.reset_flags_of(None) == ()
    flags = w0_program.reset_flags_of(
        [{"operand": "qsai_tcflag", "bad": 1}, {"operand": "qsai_scflag", "bad": 1}]
    )
    assert flags == (("qsai_tcflag", 1, None), ("qsai_scflag", 1, None))
    with pytest.raises(RuntimeError, match="reset_flags entry"):
        w0_program.reset_flags_of([{"operand": "x"}])
    with pytest.raises(RuntimeError, match="reset_flags entry"):
        w0_program.reset_flags_of([{"operand": "x", "bad": 1, "word": -1}])
    w = _w0("shadow", Schedule(strict=1))
    w.program = SimpleNamespace(reset_flags=flags)
    w.ops = SimpleNamespace(
        scratch={
            "qsai_tcflag": torch.zeros(1024, dtype=torch.int32),
            "qsai_scflag": torch.zeros(1024, dtype=torch.int32),
        }
    )
    w.check_reset_flags("after warm-up")
    w.ops.scratch["qsai_scflag"][7] = 1
    with pytest.raises(RuntimeError, match=r"qsai_scflag: 1 words at 1 \(words \[7\]"):
        w.check_reset_flags("after warm-up")
    w.program = SimpleNamespace(reset_flags=(("qsai_other", 1, None),))
    with pytest.raises(RuntimeError, match="not a scratch operand"):
        w.check_reset_flags("after warm-up")


def test_device_error_in_a_w0_call_disarms_in_warmup_and_raises_when_served(
    tmp_path, monkeypatch
):
    """Flash Ruling 167 L798 addition 1 in warm-up: after a device error in a
    W0 call the step goes to stock, and every later step too; under
    ``strict`` the error reaches the caller. A served step under serve mode
    cannot stand down on one rank (its peers are in the program's
    collectives): the error leaves this rank's marker and raises (Flash
    Ruling 211 L976), strict or not."""
    monkeypatch.setenv("VLLM_TPU_W0_MARKER_DIR", str(tmp_path))

    def fail(*a, **k):
        raise RuntimeError("TPU halted")

    def made(strict=0):
        w = _w0("serve", Schedule(first=0, every=0, readback=0, strict=strict))
        w.sink = "sink"
        w.plant_off = "off"
        w._step = fail
        w._readback_before = lambda kw: ("p", "c")
        w.program = SimpleNamespace(spec=SimpleNamespace(export_key="k"))
        # The warm-up's odd eligible steps are served program steps.
        w.eligible["warmup"] = 1
        return w

    w = made()
    assert _route(w, phase="warmup") == (False, None)
    assert w.watch.dead and "TPU halted" in w.watch.disarmed
    assert w.counts["warmup"]["stock:device_error"] == 1
    assert w.refusals == {"step_error": 1}
    w3 = made(strict=1)
    with pytest.raises(RuntimeError, match="TPU halted"):
        _route(w3, phase="warmup")
    assert w3.strict_error.endswith("step_error at warmup: RuntimeError: TPU halted")
    for strict in (0, 1):
        w2 = made(strict)
        with pytest.raises(RuntimeError, match="TPU halted"):
            _route(w2, flag=SERVE)
        assert not w2.watch.dead and w2.refusals == {}
        body = json.loads((tmp_path / "w0-marker-k-r-1.json").read_text())
        assert body["class"] == "serve_error" and body["step"] == 1
        assert body["error"] == "RuntimeError: TPU halted"


def test_timeout_lane_from_the_sidecar_and_the_watch():
    """Flash Ruling 170 L814: the ex.meta lane counting hand-off polls that
    reached their trip limit; non-zero disarms, apart from dropped rows."""
    from vllm_torchtpu.runner import w0_program as wp

    assert wp.timeout_lane_of(None) is None
    assert wp.timeout_lane_of({"form": "timeout_lane", "lane": 5}) == 5
    both = [{"form": "dropped_lane"}, {"form": "timeout_lane", "lane": 5}]
    assert wp.timeout_lane_of(both) == 5
    assert wp.cap_refusal_of(both) == w0_check.CapRefusal(dropped_lane=3)
    assert wp.cap_refusal_of({"form": "timeout_lane", "lane": 5}) is None
    with pytest.raises(RuntimeError, match="2 timeout lanes"):
        wp.timeout_lane_of([{"form": "timeout_lane", "lane": 4}] * 2)
    with pytest.raises(RuntimeError, match="not known"):
        wp.timeout_lane_of({"form": "other"})
    watch = w0_check.StepWatch(
        refusal=w0_check.CapRefusal(dropped_lane=3), timeout_lane=5
    )
    meta = np.zeros((8, 128), np.int32)
    meta[0, :2] = [10, 100]
    watch.push(1, "serving", ("a",), W, meta, None)
    assert len(watch.drain(lambda t: t)) == 1 and watch.seen is None
    meta[0, 5] = 2  # planted: two polls reached their trip limit
    watch.push(2, "serving", ("a",), W, meta, None)
    lines = watch.drain(lambda t: t)
    assert lines[1].startswith("TIMEOUT serving step 2: 2 hand-off polls")
    watch.disarm(watch.seen is not None)
    assert watch.timeout_steps == 1 and watch.overcap_steps == 0
    assert watch.disarmed.startswith("timed-out polls")


def _meta(timeouts: int, lane: int = 4) -> torch.Tensor:
    """A live ex.meta write ([64, 128], lanes on row 0) with ``timeouts`` in
    the timeout lane."""
    meta = torch.zeros(64, 128, dtype=torch.int32)
    meta[0, :2] = torch.tensor([10, 100])
    meta[0, lane] = timeouts
    return meta


def test_planted_timeout_count_faults_the_first_served_step(monkeypatch):
    """Flash Ruling 190 L887 under serve mode: the timeout lane is sticky from
    W0's bind; a non-zero words[timeout_lane] on a served step is that step's
    fault in rank 0's report, the line says the count is since bind, and the
    ranks do not disarm on their own (the core turns W0 off)."""
    w = _w0("serve", Schedule(first=0, every=0, readback=0))
    w.watch.timeout_lane = 4
    w.sink = "sink"
    w.plant_off = "off"
    w.summary_order = (0,)
    monkeypatch.setattr(
        w,
        "_step",
        lambda *a, **k: ("m", "s", "x", "sel", _summary(_meta(3)[0])),
        raising=False,
    )
    assert _route(w, flag=SERVE)[0] is True
    rep = w.take_report(SimpleNamespace(warmup_done=True)).finish()
    assert rep.faults == {0: "timeout"} and w.watch.timeout_steps == 1
    (line,) = [x for x in rep.lines if "timeout" in x]
    assert line == "SERVED FAULT step 1: rank 0 timeout: 3 timed-out polls since bind"
    assert w.watch.disarmed is None and w.counts["serving"] == {"served": 1}


def test_warmup_refuses_to_arm_on_a_timeout_left_by_a_clean_call(monkeypatch):
    """Flash Ruling 190 L887: the warm-up's calls are clean, so a timeout lane
    above 0 after them is a real timeout and W0 is not armed (no baseline is
    taken at arm). The last program step's words, which wait for the next
    program step, are read at the warm-up's end: their TIMEOUT disarms W0 for
    the process, so the refusal after warm-up is logged as already disarmed
    and stock serves. A clean warm-up logs the count since bind, 0, and goes
    on to the hash."""
    import contextlib
    import sys

    tr = SimpleNamespace(
        _warmup_sampling_kwargs=lambda head: [{}],
        _suspend_kv_transfer_group=contextlib.nullcontext,
        _spec_warmup_steps=lambda runner: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.tpu_runner", tr)
    import vllm_torchtpu.runner as runner_pkg

    monkeypatch.setattr(runner_pkg, "tpu_runner", tr, raising=False)
    info = []
    monkeypatch.setattr(
        w0_step.logger, "info", lambda fmt, *a: info.append(fmt % a), raising=False
    )
    w = _w0("serve")
    w.program = SimpleNamespace(reset_flags=())
    w.other_roles = ["meta"]
    hashed = []
    w.log_hash = lambda: hashed.append(1)
    planted = {}

    def batch(r, small, short, **kw):
        # A served warm-up program step: the last step's words are read now,
        # its own at the next program step.
        w._drain()
        d = w0_step.Pending("E", None, r, "warmup", [100] * r)
        w._watch_push(d, ("m", "s", "x", "sel", _meta(planted.get(r, 0))))
        w._count("warmup", "served")

    runner = SimpleNamespace(
        _shard_head_owner=None,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        max_num_reqs=4,
        num_tokens_paddings=[16, 256],
        _warmup_spec_batch=batch,
        device=torch.device("cpu"),
    )
    errors = []
    monkeypatch.setattr(
        w0_step.logger, "error", lambda fmt, *a: errors.append(fmt % a), raising=False
    )
    w.watch = w0_check.StepWatch(timeout_lane=4)
    planted[4] = 2  # the warm-up's last call left two timed-out polls
    w.warmup(runner)
    assert w.watch.last_timeout == 2
    assert w.watch.disarmed == "timed-out polls at warmup step 2: 2 since bind"
    (refused,) = [e for e in errors if e.startswith("q38 W0 REFUSED (timeout_after")]
    assert "1 program steps on this rank read meta[4] non-zero (last 2" in refused
    assert "already disarmed: timed-out polls at warmup step 2" in refused
    hashed.clear()
    w.watch = w0_check.StepWatch(timeout_lane=4)
    w.counts["warmup"] = {}
    planted.clear()
    w.warmup(runner)
    assert hashed == [1] and w.watch.disarmed is None
    assert "q38 W0 timed-out polls since bind after warm-up: meta[4] reads 0" in info


def test_dry_run_over_its_bound_disarms_on_every_rank(monkeypatch):
    """Flash Ruling 170 L814: a serving shadow step's dry run over its
    wall-time bound is counted and disarms W0 once any rank read one; warm-up
    steps (compiles) and runs within the bound do not."""
    w = _w0("shadow")
    w.watch = w0_check.StepWatch(dry_bound_ms=50.0)
    w.shadows = 3
    w.tp = None
    seen = []
    w._any_rank = lambda over: seen.append(over) or over
    warn = []
    monkeypatch.setattr(
        w0_step.logger, "warning", lambda fmt, *a: warn.append(fmt % a), raising=False
    )
    ms = 1_000_000

    def pend(phase):
        return w0_step.Pending("E", None, 64, phase, [100] * 64)

    w._bound_dry_run(pend("warmup"), {"dry": (0, 900 * ms)})
    w._bound_dry_run(pend("serving"), {"dry": (0, 49 * ms)})
    w._bound_dry_run(pend("serving"), {"front": (0, 20 * ms), "call": (0, 25 * ms)})
    assert seen == [False, False] and w.watch.disarmed is None
    assert w.watch.dry_over_steps == 0
    w._bound_dry_run(pend("serving"), {"front": (0, 20 * ms), "call": (0, 40 * ms)})
    assert seen[-1] is True and w.watch.dry_over_steps == 1
    assert w.watch.disarmed == (
        "dry run of 60.0 ms over its bound of 50 ms at serving shadow step 3"
    )
    (over,) = warn
    assert over.startswith("q38 W0 DRY RUN OVER BOUND (rank 0): dry run of 60.0 ms")
    assert "the step's pieces (ms) {'front': 20.0, 'call': 40.0}" in over
    assert w.refusals == {"dry_bound": 1}

    # Another rank's run over the bound disarms this one, whose own was within.
    other = _w0("shadow")
    other.watch = w0_check.StepWatch(dry_bound_ms=50.0)
    other._any_rank = lambda over: True
    other._bound_dry_run(pend("serving"), {"dry": (0, 10 * ms)})
    assert other.watch.disarmed == "a dry run over its bound on another rank"
    assert other.watch.dry_over_steps == 0


class _StepGraph(nn.Module):
    """A step model holding its weights as parameters under names given in
    some order (as ``_hold_weights`` names them), reading them in the
    program's call order, with an optional constant baked into the code."""

    def __init__(self, order, constant=None):
        super().__init__()
        self.names = {}
        for i, name in enumerate(order):
            setattr(self, f"w0_w{i}", nn.Parameter(torch.ones(2), requires_grad=False))
            self.names[name] = f"w0_w{i}"
        self.constant = constant

    def forward(self, x):
        out = [x * getattr(self, self.names[n]) for n in ("a", "b", "c")]
        if self.constant is not None:
            out.append(x + self.constant)
        return out


def _fingerprint(module):
    from torch import fx

    from vllm_torchtpu.compilation.tpu_compiler import _graph_fingerprint

    return _graph_fingerprint(fx.symbolic_trace(module))


def test_gate5_declines_w0_on_every_rank_when_a_rank_traces_another_graph(
    tmp_path, monkeypatch
):
    """Flash L870's planted control: a rank whose step graph differs (its
    weights named in another order, or a rank-dependent constant in the code)
    has another graph fingerprint, gate 5 reads DIFFER from the ranks'
    artifacts and every rank declines W0; the same graph on every rank reads
    ONE."""
    import pickle

    import vllm.envs as venvs

    base = _fingerprint(_StepGraph(("a", "b", "c")))
    assert base == _fingerprint(_StepGraph(("a", "b", "c")))
    shuffled = _fingerprint(_StepGraph(("b", "a", "c")))
    constant = _fingerprint(_StepGraph(("a", "b", "c"), constant=3))
    assert len({base, shuffled, constant}) == 3

    def lay(root, prints):
        for r, fp in enumerate(prints):
            d = root / "torch_compile_cache" / "c0ffee" / f"rank_{r}_0" / w0_step.TAG
            d.mkdir(parents=True)
            handle = SimpleNamespace(
                key="artifact_compile_range_256_256_subgraph_0", fingerprint=fp
            )
            (d / "artifact_compile_range_256_256_subgraph_0").write_bytes(
                pickle.dumps(handle)
            )

    def run(root):
        monkeypatch.setattr(venvs, "VLLM_CACHE_ROOT", str(root))
        cache = str(root / "torch_compile_cache")
        monkeypatch.setattr(
            w0_check,
            "gather_strings",
            lambda value, group, world: (
                [w0_check.artifact_hash(cache, r, w0_step.TAG)[0] for r in range(8)]
                if not value.startswith("{")
                else [value] * 8
            ),
        )
        states = []
        for r in range(8):
            w = _w0("serve")
            w.tp = SimpleNamespace(rank_in_group=r, cpu_group=None, world_size=8)
            w.mesh_order = tuple(range(8))
            w.program = SimpleNamespace(
                spec=SimpleNamespace(
                    rev="r",
                    walk_snap=None,
                    walked=lambda: False,
                    package="p",
                    export_key="k",
                ),
                rank_order=tuple(range(8)),
            )
            w.log_hash()
            w.sink, w.plant_off = "sink", "off"
            w._step = lambda *a, **k: ("m", "s", "x", "sel", None)
            served, _ = _route(w, flag=SERVE)
            states.append((w.hash_state, served, dict(w.counts["serving"])))
        return states

    for name, prints in (
        ("shuffled", [base] * 7 + [shuffled]),
        ("constant", [base] * 4 + [constant] * 4),
    ):
        root = tmp_path / name
        lay(root, prints)
        for state, served, counts in run(root):
            assert state == "differ" and not served, name
            assert counts == {"stock:hash_differ": 1}, name
    root = tmp_path / "same"
    lay(root, [base] * 8)
    assert all(state == "one" for state, _, _ in run(root))


def test_real_chip_arm_needs_the_timeout_lane():
    """Flash Ruling 173 L824: a stored module without its timeout lane is
    refused on real chips and accepted under the fake plugin (gate B)."""
    from vllm_torchtpu.runner import w0_program as wp

    bare = SimpleNamespace(side={"key": "k"}, timeout_lane=None)
    with pytest.raises(RuntimeError, match="no timeout lane"):
        wp.check_real_chip_arm(bare, fake=False)
    wp.check_real_chip_arm(bare, fake=True)
    wp.check_real_chip_arm(
        SimpleNamespace(side={"key": "k"}, timeout_lane=5), fake=False
    )
    wp.check_real_chip_arm(
        SimpleNamespace(timeout_lane=None), fake=False
    )  # no stored module


# Live-row step tables (Flash Ruling 192 L894) -----------------------------------------

# fb94c309c1179a0f77818144's sidecar on the share (cmp-w0timeout's store of
# 1380ba5b9): live_rows in the static pack at (1024, 2), 256 on every rank.
# W0_COMPARE_STORE names that store's directory (not in the repo); the test skips
# without it.
_W0_STORE = __import__("os").environ.get("W0_COMPARE_STORE", "")
FB94_SIDECAR = (
    __import__("os").path.join(_W0_STORE, "fb94c309c1179a0f77818144.json")
    if _W0_STORE
    else ""
)
# Its static layout's first ten tables, copied from that sidecar.
FB94_STATIC_HEAD = {
    "waves": (0, 2),
    "wave_rows": (128, 2),
    "layers": (256, 94),
    "nlayers": (384, 2),
    "shard_row0": (512, 2),
    "ep_start": (640, 2),
    "route_mode": (768, 2),
    "dcp_pos": (896, 2),
    "live_rows": (1024, 2),
    "qsa_sink_on": (1152, 47),
}


@pytest.mark.parametrize("live", [33, 64])
def test_live_rows_fill_is_the_count_fin_live_predicts(live):
    """live_rows and live_rows_d at their [2] operands every step: Compare's
    rule (StepServe.live_fill: word 0 the live requests x q, q 4 and 1, word
    1 nought) at the step's live requests; the live mask live_rows gives is
    the one FinLive predicts from the step's request ids, which the static
    form's 256 rows meet only at 64 live requests."""
    req = 64
    valid = torch.zeros(req * W, dtype=torch.bool)
    valid[: live * W] = True
    t = w0_tables.fill_tables(
        gdn_state_indices=[torch.arange(req, dtype=torch.int32)] * 2,
        read_offsets=torch.zeros(req, dtype=torch.int32),
        context_lens=torch.full((req,), 50),
        positions=torch.arange(req * W),
        valid_tokens=valid,
        window=W,
        requests=req,
    )
    slot = w0_interface.OperandSlot
    dev = w0_interface.FILL_DEVICE
    spec = SimpleNamespace(
        operands=(
            slot("live_rows", "table", (2,), torch.int32, dev),
            slot("live_rows_d", "table", (2,), torch.int32, dev),
        )
    )
    rows, reqs = w0_step.program_args(
        spec, rows={}, tables=t, host={}, weights={}, ops=None
    )
    assert rows.tolist() == [live * W, 0] and reqs.tolist() == [live, 0]
    assert rows.dtype == reqs.dtype == torch.int32
    req_ids = [f"r{i}" for i in range(live)]
    fin = np.zeros((req * W, 128), np.int32)
    fin[:, 1] = np.arange(req * W) < int(rows[0])
    assert w0_check.FinLive().mismatch(fin, len(req_ids) * W) is None
    fin[:, 1] = 1
    static = w0_check.FinLive().mismatch(fin, len(req_ids) * W)
    assert (static is None) == (live == 64)


def _program_of_sidecar(side, window=W):
    """The engine's view of a stored module's tables from its sidecar: the
    static layout, each step table of the call form with its filler as the
    program decides it (``StepServeProgram.fill_of`` over the fill spec)."""
    from vllm_torchtpu.runner import w0_program as wp

    p = SimpleNamespace(fill=side["fill_spec"], fill_rules={})
    p.layout = {n: tuple(v) for n, v in side["inputs"]["static_layout"].items()}
    ops = tuple(
        w0_interface.OperandSlot(
            c["arg"],
            "table",
            tuple(c["shape"]),
            wp.torch_dtype(c["dtype"]),
            wp.StepServeProgram.fill_of(p, c["arg"]),
        )
        for c in side["inputs"]["call_form"]
        if c["role"] == "table" and c["arg"] != "serve:static"
    )
    p.spec = SimpleNamespace(
        operands=ops, binding=SimpleNamespace(window=window), export_key=side["key"]
    )
    return p


def _moved(side):
    """``side`` with live_rows a step table, as Compare's 6f0bc30bf lays it."""
    import copy

    side = copy.deepcopy(side)
    del side["inputs"]["static_layout"]["live_rows"]
    side["inputs"]["call_form"].append(
        {"arg": "live_rows", "role": "table", "shape": [2], "dtype": "int32"}
    )
    side["fill_spec"]["tables"]["live_rows"] = {
        "rule": "live_rows",
        "q": 4,
        "words": 2,
        "dtype": "int32",
    }
    return side


def _check_static_form_refused(side):
    from vllm_torchtpu.runner import w0_program as wp

    p = _program_of_sidecar(side)
    assert p.layout["live_rows"] == (1024, 2)
    assert not [o for o in p.spec.operands if o.name in wp.LIVE_STEP_TABLES]
    with pytest.raises(wp.W0ProgramError) as e:
        wp.check_live_tables(p, fake=False)
    msg = str(e.value)
    assert (
        f"{side['key']}'s static pack carries live_rows (offset, words) (1024, 2)"
        in msg
    )
    assert "no live-row table" in msg and "not bound" in msg
    # Gate B's compile on the fake plugin goes on (logged).
    wp.check_live_tables(p, fake=True)
    q = _program_of_sidecar(_moved(side))
    (o,) = [o for o in q.spec.operands if o.name == "live_rows"]
    assert o.fill == w0_interface.FILL_DEVICE and o.name in w0_interface.FILLED_TABLES
    wp.check_live_tables(q, fake=False)
    with pytest.raises(wp.W0ProgramError, match="live_rows: 4 rows a request"):
        wp.check_live_tables(_program_of_sidecar(_moved(side), window=3), fake=False)
    other = _moved(side)
    other["fill_spec"]["tables"]["live_rows"]["rule"] = "live_rows_v2"
    with pytest.raises(wp.W0ProgramError, match="not the engine's device fill"):
        wp.check_live_tables(_program_of_sidecar(other), fake=False)


def test_static_live_rows_refused_at_bind_fb94c309_head():
    """Flash Ruling 192 L894's planted control on fb94c309's static layout
    head (copied): live_rows in the static pack and no live-row step table is
    refused at bind on real chips by name; the form with live_rows a step
    table under Compare's rule binds, the engine's device fill filling it."""
    side = {
        "key": "fb94c309c1179a0f77818144",
        "inputs": {
            "static_layout": {n: list(v) for n, v in FB94_STATIC_HEAD.items()},
            "call_form": [
                {
                    "arg": "serve:static",
                    "role": "table",
                    "shape": [9088],
                    "dtype": "int32",
                },
                {"arg": "gdn_nreq", "role": "table", "shape": [2], "dtype": "int32"},
                {"arg": "qsa_req", "role": "table", "shape": [1024], "dtype": "int32"},
            ],
        },
        "fill_spec": {
            "q": 4,
            "tables": {
                "gdn_nreq": {"rule": "gdn_fill"},
                "qsa_req": {"rule": "qsa_fill.fill", "kind": "t3"},
            },
        },
    }
    _check_static_form_refused(side)


@pytest.mark.skipif(
    not __import__("os").path.exists(FB94_SIDECAR),
    reason="fb94c309's sidecar on the share",
)
def test_static_live_rows_refused_at_bind_fb94c309_sidecar():
    """The same control on fb94c309's whole sidecar form as the store wrote
    it (every static table, every step table of its call form, its fill
    spec)."""
    import json

    with open(FB94_SIDECAR) as fh:
        side = json.load(fh)
    head = dict(list(side["inputs"]["static_layout"].items())[:10])
    assert {n: tuple(v) for n, v in head.items()} == FB94_STATIC_HEAD
    _check_static_form_refused(side)


def test_reset_flag_polled_words_alone_refuse(monkeypatch):
    """A reset flag whose sidecar entry names the words a poll reads
    ("polled_words", else "word") is refused only when one of them holds the
    bad value; other words at it (the stale SMEM line tc_post copies into
    words 1-127) are named in a logged line, not refused. Without them every
    word is refused, by index."""
    from vllm_torchtpu.runner import w0_program

    warn = []
    monkeypatch.setattr(
        w0_step.logger, "warning", lambda fmt, *a: warn.append(fmt % a), raising=False
    )
    # 539dba728e411e0cadc646ad's entries, and one without words.
    flags = w0_program.reset_flags_of(
        [
            {"operand": "qsai_tcflag", "bad": 1, "word": 0, "polled_words": [0]},
            {"operand": "qsai_scflag", "bad": 1, "word": 0, "polled_words": [0, 16]},
            {"operand": "qsai_other", "bad": 1},
        ]
    )
    assert flags == (
        ("qsai_tcflag", 1, (0,)),
        ("qsai_scflag", 1, (0, 16)),
        ("qsai_other", 1, None),
    )
    assert w0_program.reset_flags_of([{"operand": "f", "bad": 1, "word": 3}]) == (
        ("f", 1, (3,)),
    )
    with pytest.raises(RuntimeError, match="reset_flags entry"):
        w0_program.reset_flags_of([{"operand": "f", "bad": 1, "polled_words": []}])
    w = _w0("shadow", Schedule(strict=1))
    w.program = SimpleNamespace(reset_flags=flags)
    tc = torch.zeros(1024, dtype=torch.int32)
    tc[:128] = 12
    tc[[5, 9]] = 1
    sc = torch.zeros(1024, dtype=torch.int32)
    other = torch.zeros(1024, dtype=torch.int32)
    w.ops = SimpleNamespace(
        scratch={"qsai_tcflag": tc, "qsai_scflag": sc, "qsai_other": other}
    )
    w.check_reset_flags("after warm-up")
    (line,) = warn
    assert "qsai_tcflag: 2 words at 1 (words [5, 9]" in line
    assert "its polled words [0] at [12]; outside the polled words, not refused" in line
    tc[0] = 1
    with pytest.raises(
        RuntimeError, match=r"words \[0, 5, 9\].*its polled words \[0\] at \[1\]"
    ):
        w.check_reset_flags("after warm-up")
    tc[0] = 12
    sc[16] = 1  # the second SparseCore's ready word, which tc_wait polls
    with pytest.raises(
        RuntimeError, match=r"qsai_scflag: .*polled words \[0, 16\] at \[0, 1\]"
    ):
        w.check_reset_flags("after warm-up")
    sc[16] = 0
    other[300] = 1
    with pytest.raises(RuntimeError, match=r"qsai_other: 1 words at 1 \(words \[300\]"):
        w.check_reset_flags("after warm-up")
    w.program = SimpleNamespace(reset_flags=(("qsai_tcflag", 1, (0, 1024)),))
    with pytest.raises(
        RuntimeError, match=r"1024 words, its polled words are \[0, 1024\]"
    ):
        w.check_reset_flags("after warm-up")


def test_refusals_at_warmup_end_disarm_unless_strict(monkeypatch):
    """Flash Ruling 193 L902: a W0 refusal never stops the server. Each class
    at the warm-up's end (FIN NOT LIVE and timed-out polls read by the last
    drain, timed-out polls after warm-up, a stuck reset flag, no program
    step) disarms W0, is counted and logged, and the warm-up ends with stock
    serving; under ``strict`` the first refusal raises at the warm-up's end."""
    import contextlib
    import sys

    tr = SimpleNamespace(
        _warmup_sampling_kwargs=lambda head: [{}],
        _suspend_kv_transfer_group=contextlib.nullcontext,
        _spec_warmup_steps=lambda runner: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.tpu_runner", tr)
    import vllm_torchtpu.runner as runner_pkg

    monkeypatch.setattr(runner_pkg, "tpu_runner", tr, raising=False)
    errors = []
    monkeypatch.setattr(
        w0_step.logger, "error", lambda fmt, *a: errors.append(fmt % a), raising=False
    )
    hashed = []
    state = {}

    def batch(r, small, short, **kw):
        w = state["w0"]
        if not state["steps"]:
            w._count("warmup", "stock:mixed")
            return
        try:
            w._drain()
        except RuntimeError:
            return  # the runner's spec warm-up logs a failed batch and goes on
        d = w0_step.Pending("E", None, r, "warmup", [100] * r, tuple(range(r)))
        fin = torch.zeros(4 * W, 128, dtype=torch.int32)
        # The static live rows mark every row live, whatever the count.
        fin[:, 1] = 1 if state["static"] else (torch.arange(4 * W) < r * W).int()
        w._watch_push(d, ("m", "s", "x", "sel", _meta(state["timeouts"]), fin))
        w._count("warmup", "shadow")

    runner = SimpleNamespace(
        _shard_head_owner=None,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        max_num_reqs=4,
        num_tokens_paddings=[16, 256],
        _warmup_spec_batch=batch,
        device=torch.device("cpu"),
    )

    def run(static=False, timeouts=0, stuck=True, steps=True, strict=0):
        w = _w0("shadow", Schedule(strict=strict))
        w.watch = w0_check.StepWatch(timeout_lane=4, fin_live=w0_check.FinLive())
        w.other_roles = ["meta", "rowfinite"]
        w.log_hash = lambda: hashed.append(1)
        tc = torch.zeros(1024, dtype=torch.int32)
        tc[1] = int(stuck)
        w.program = SimpleNamespace(reset_flags=(("qsai_tcflag", 1, None),))
        w.ops = SimpleNamespace(scratch={"qsai_tcflag": tc})
        state.update(w0=w, static=static, timeouts=timeouts, steps=steps)
        errors.clear()
        hashed.clear()
        w.warmup(runner)
        refused = [e for e in errors if e.startswith("q38 W0 REFUSED (")]
        return w, refused

    # The static form at 3 of 4 requests: FIN NOT LIVE at warm-up step 1, then
    # the stuck flag after warm-up.
    w, (fin, flag) = run(static=True)
    assert fin.startswith("q38 W0 REFUSED (watch, rank 0): ex.fin not live at warmup")
    assert fin.endswith("W0 disarmed for the process; stock serves every step")
    assert "reset flags after warm-up: qsai_tcflag: 1 words at 1 (words [1]" in flag
    assert "already disarmed: ex.fin not live at warmup step 1" in flag
    assert w.refusals == {"watch": 1, "reset_flag": 1} and hashed == [1]
    # Timed-out polls at warm-up: the drain's TIMEOUT, then both checks after it.
    w, refused = run(timeouts=2)
    assert w.refusals == {"watch": 1, "timeout_after_warmup": 1, "reset_flag": 1}
    assert "timed-out hand-off polls after warm-up: 2 program steps" in refused[1]
    # Armed until the end: the stuck flag alone disarms.
    w, (flag,) = run()
    assert flag.startswith("q38 W0 REFUSED (reset_flag, rank 0): VLLM_TPU_W0: reset")
    assert flag.endswith("W0 disarmed for the process; stock serves every step")
    assert w.watch.disarmed.startswith("VLLM_TPU_W0: reset flags after warm-up")
    assert hashed == [1]
    # No program step in warm-up.
    w, (none,) = run(stuck=False, steps=False)
    assert "the warm-up ran no W0 program step" in none
    assert w.refusals == {"warmup_no_step": 1}
    # strict: each raises, the drain's at the warm-up's end with its own reason.
    for kw, match in (
        ({"static": True}, r"strict, refusal watch: ex\.fin not live at warmup step 1"),
        ({"timeouts": 2}, r"strict, refusal watch: timed-out polls at warmup step 1"),
        ({}, r"strict, refusal reset_flag: .*qsai_tcflag: 1 words at 1 \(words \[1\]"),
        ({"stuck": False, "steps": False}, "strict, refusal warmup_no_step"),
    ):
        with pytest.raises(RuntimeError, match=match):
            run(strict=1, **kw)
        assert hashed == []


def test_refusals_disarm_unless_strict(monkeypatch):
    """Flash Ruling 193 L902: timed-out polls read by the drain (at a warm-up
    served step's next entry; a served step under serve mode reports them
    instead) and a serving shadow step's dry run over its bound disarm W0,
    counted, with stock serving; under ``strict`` each raises to the
    runner."""
    for strict in (0, 1):
        w = _w0("serve", Schedule(first=0, every=0, readback=0, strict=strict))
        w.watch.timeout_lane = 4
        w.sink = "sink"
        w.plant_off = "off"
        w.other_roles = ["meta"]
        w._readback_before = lambda kw: (
            torch.tensor([7], dtype=torch.int32),
            torch.zeros((1, 2), dtype=torch.long),
        )
        w.pool = None
        w.checksum_program = lambda pool, pages: torch.zeros((1, 2), dtype=torch.long)
        monkeypatch.setattr(
            w,
            "_step",
            lambda *a: ("m", "s", torch.ones(256, 8), "sel", _meta(3)),
            raising=False,
        )
        w.eligible["warmup"] = 1
        assert _route(w, phase="warmup")[0] is True
        w.eligible["warmup"] = 1
        if strict:
            with pytest.raises(RuntimeError, match="strict, refusal watch: timed-out"):
                _route(w, phase="warmup")
        else:
            assert _route(w, phase="warmup") == (False, None)
            assert w.counts["warmup"] == {"served": 1, "stock:disarmed": 1}
        assert w.refusals == {"watch": 1}
        d = _w0("shadow", Schedule(strict=strict))
        d.watch = w0_check.StepWatch(dry_bound_ms=50.0)
        d._any_rank = lambda over: over
        p = w0_step.Pending("E", None, 64, "serving", [100] * 64)
        over = {"dry": (0, 60_000_000)}
        if strict:
            with pytest.raises(
                RuntimeError, match="strict, refusal dry_bound: dry run"
            ):
                d._bound_dry_run(p, over)
        else:
            d._bound_dry_run(p, over)
            assert d.watch.disarmed.startswith("dry run of 60.0 ms over its bound")
        assert d.refusals == {"dry_bound": 1}


def test_gate5_declines_on_a_rank_with_its_own_compile(tmp_path, monkeypatch):
    """Flash Ruling 193 L897 (L870, D8): on every pod, a rank past the first
    holding its own compile of the step model (a file not rank 0's) declines
    W0 on every rank, counted as a gate 5 refusal; every rank linking rank
    0's file keeps W0; under ``strict`` the decline raises."""
    import json

    import vllm.envs as venvs

    assert w0_check.own_compile_ranks([{"a": "1:1"}] * 8) == []
    assert w0_check.own_compile_ranks(
        [{"a": "1:1"}] * 3 + [{"a": "1:9"}] + [{"a": "1:1", "b": "1:2"}] + [{}] * 3
    ) == [3, 4]
    monkeypatch.setattr(venvs, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(
        w0_check,
        "executable_hash",
        lambda root, rank, tag, gather: ("one", "h", ["h"] * 8, 1),
    )
    monkeypatch.setattr(w0_check, "artifact_inodes", lambda root, rank, tag: {})

    def run(inodes, strict=0):
        monkeypatch.setattr(
            w0_check,
            "gather_strings",
            lambda value, group, world: [json.dumps(x) for x in inodes],
        )
        out = []
        for r in range(8):
            w = _w0("serve", Schedule(first=0, every=0, readback=0, strict=strict))
            w.tp = SimpleNamespace(rank_in_group=r, cpu_group=None, world_size=8)
            w.mesh_order = tuple(range(8))
            w.program = SimpleNamespace(
                spec=SimpleNamespace(
                    rev="r",
                    walk_snap=None,
                    walked=lambda: False,
                    package="p",
                    export_key="k",
                ),
                rank_order=tuple(range(8)),
            )
            w.log_hash()
            out.append(w)
        return out

    linked = [{"artifact_0": "64:7"}] * 8
    assert all(w.hash_state == "one" and not w.refusals for w in run(linked))
    own = linked[:5] + [{"artifact_0": "64:9"}] + linked[6:]
    for w in run(own):
        assert w.hash_state == "differ" and w.refusals == {"gate5": 1}
        assert _route(w, flag=SERVE) == (False, None)
        assert w.counts["serving"] == {"stock:hash_differ": 1}
    with pytest.raises(
        RuntimeError, match=r"strict, refusal gate5: gate 5: ranks \[5\]"
    ):
        run(own, strict=1)


# Before arm (Flash Ruling 194 L904) ----------------------------------------------

LOAD_PHASES = ("mesh", "spec", "load", "real_chip_arm", "live_tables", "bind")


def test_bind_names_each_phase_before_arm():
    """The bind marks each phase before arm, so a failure there is counted by
    class: the TP / EP mesh and placement, the PLE / stage / sink / pool
    checks, the program's load, the real-chip arm, the live tables, the mesh
    order, the walk order, the spec, the operand bind and the programs."""
    import inspect

    src = inspect.getsource(w0_step.W0._bind_and_warmup)
    for cls in LOAD_PHASES:
        assert f'self._load_phase = "{cls}"' in src, cls


@pytest.mark.parametrize("cls", LOAD_PHASES)
def test_a_failure_before_arm_leaves_stock_serving(cls, monkeypatch):
    """Flash Ruling 194 L904, each class before arm with strict off: W0 is not
    loaded (one NOT LOADED line with the class and reason, counted), every
    device tensor the bind took is released and the HBM W0 still holds is
    stated, and every later step is stock's; under strict the failure
    reaches the runner."""
    import weakref

    errors = []
    monkeypatch.setattr(
        w0_step.logger, "error", lambda fmt, *a: errors.append(fmt % a), raising=False
    )
    frees = iter([9 * 2**30, 9 * 2**30 - 2**29])
    monkeypatch.setattr(w0_step, "hbm_free", lambda device: next(frees))
    held = []

    def failing(runner, w):
        w.tp = SimpleNamespace(rank_in_group=3, world_size=8, cpu_group=None)
        w._load_phase = cls
        w.save_buf = torch.zeros(1024, dtype=torch.int32)
        w.kv = SimpleNamespace(buf=torch.zeros(256))
        held.extend([weakref.ref(w.save_buf), weakref.ref(w.kv.buf)])
        raise RuntimeError(f"planted {cls} failure")

    # The ranks agree on the bind (Flash Ruling 208 L962): rank 3 failed.
    gathered = []
    monkeypatch.setattr(
        w0_check,
        "gather_strings",
        lambda value, group, world: gathered.append(value)
        or ["", "", "", value, "", "", "", ""],
    )
    w = _w0("shadow")
    w.not_loaded = None
    w.kv = None
    monkeypatch.setattr(w, "_bind_and_warmup", lambda runner: failing(runner, w))
    w.bind_and_warmup(SimpleNamespace(device=torch.device("cpu")))
    assert gathered == [cls]
    assert w.not_loaded == (cls, f"RuntimeError: planted {cls} failure")
    assert w.refusals == {f"load:{cls}": 1}
    assert all(ref() is None for ref in held)
    assert "save_buf" not in vars(w) and w.kv is None and w.tp.rank_in_group == 3
    (line,) = errors
    assert line == (
        f"q38 W0 NOT LOADED ({cls}, rank 3): RuntimeError: planted {cls} failure; "
        "stock serves every step; W0 still holds 0.50 GiB of HBM (free 9.00 GiB "
        "before the bind, 8.50 GiB now)"
    )
    _assert_inert(w)
    s = _w0("shadow", Schedule(strict=1))
    s.not_loaded = None
    monkeypatch.setattr(s, "_bind_and_warmup", lambda runner: failing(runner, s))
    frees = iter([0, 0])
    with pytest.raises(RuntimeError, match=f"planted {cls} failure"):
        s.bind_and_warmup(SimpleNamespace(device=torch.device("cpu")))
    assert s.not_loaded is None


def test_the_real_bind_failing_at_its_first_phase_is_not_loaded(monkeypatch):
    """The bind itself, failing at the TP group (the mesh phase), with strict
    off: not loaded, and stock serves."""
    import vllm.distributed

    def no_group():
        raise RuntimeError("no TP group")

    monkeypatch.setattr(vllm.distributed, "get_tp_group", no_group)
    monkeypatch.setattr(w0_step, "hbm_free", lambda device: None)
    w = _w0("shadow")
    w.not_loaded = None
    w.bind_and_warmup(SimpleNamespace(device=torch.device("cpu")))
    assert w.not_loaded == ("mesh", "RuntimeError: no TP group")
    _assert_inert(w)


def test_w0_settings_stay_out_of_the_stock_compile_key(monkeypatch):
    """Flash Ruling 194 L904: a W0 that is not loaded compiles nothing of its
    own and changes no stock program: the switch, its program, its root and
    its bound and the planted compile failure (a test switch) are outside the
    compile key, so the stock programs' keys equal the W0-off process's."""
    from vllm_torchtpu.compilation.tpu_compiler import _tpu_compile_env_factors

    names = (
        "VLLM_TPU_W0",
        "VLLM_TPU_W0_PROGRAM",
        "TPU_MK_PROGRAM_ROOT",
        "VLLM_TPU_W0_DRY_BOUND_MS",
        "VLLM_TPU_W0_PLANT_COMPILE_FAILURE",
    )
    for n in names:
        monkeypatch.delenv(n, raising=False)
    off = _tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_W0", "shadow;plant=33;strict")
    monkeypatch.setenv("VLLM_TPU_W0_PROGRAM", "/root/w0root/w0-539dba72.json")
    monkeypatch.setenv("TPU_MK_PROGRAM_ROOT", "/root/w0root")
    monkeypatch.setenv("VLLM_TPU_W0_DRY_BOUND_MS", "500")
    monkeypatch.setenv("VLLM_TPU_W0_PLANT_COMPILE_FAILURE", "0")
    assert _tpu_compile_env_factors() == off


def test_binding_normalizes_qsa_layer_types():
    """transformers relabels Qwen4Exp full_attention layers to indexed_attention;
    W0._binding() must normalize QSA aliases so Binding.qsa_layers matches."""
    w = object.__new__(w0_step.W0)
    w.k = K
    w.sink_owner = SimpleNamespace(compress_ratio=4, token_topk=2048)
    w.tp = SimpleNamespace(world_size=8)
    w.sink = SimpleNamespace(shape=(257, 2051))
    w.pool = SimpleNamespace(shape=(110592, 512, 1, 4, 256))
    runner = SimpleNamespace(
        max_num_tokens=256,
        max_num_reqs=64,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                hc_count=4,
                num_hidden_layers=4,
                layer_types=[
                    "linear_attention",
                    "indexed_attention",
                    "qwen_sparse_attention",
                    "full_attention",
                ],
            )
        ),
    )
    binding = w._binding(runner)
    assert binding.layer_types == (
        "linear_attention",
        "full_attention",
        "full_attention",
        "full_attention",
    )
    assert binding.qsa_layers == (1, 2, 3)


def test_partial_rotary_factor_reads_rope_parameters():
    """Qwen4ExpTextConfig stores partial_rotary_factor inside rope_parameters."""
    cfg_dict = SimpleNamespace(rope_parameters={"partial_rotary_factor": 0.25})
    assert w0_step._partial_rotary_factor(cfg_dict) == 0.25
    cfg_attr = SimpleNamespace(partial_rotary_factor=0.5)
    assert w0_step._partial_rotary_factor(cfg_attr) == 0.5
    cfg_both = SimpleNamespace(
        rope_parameters={"partial_rotary_factor": 0.25}, partial_rotary_factor=0.5
    )
    assert w0_step._partial_rotary_factor(cfg_both) == 0.25


def test_init_accepts_ms32_and_checks_min_live_bound(monkeypatch):
    """W0 accepts max_num_reqs=32 with max_num_tokens=128 (for w32-eng) and
    bounds VLLM_TPU_W0_MIN_LIVE against max_num_reqs."""
    runner = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=K),
        max_num_reqs=32,
        max_num_tokens=128,
        _dp_lockstep_enabled=lambda: False,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "serve", raising=False)
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0_MIN_LIVE", 17, raising=False)
    w = w0_step.maybe_create(runner)
    assert w is not None and w.not_loaded is None and w.min_live == 17

    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0_MIN_LIVE", 33, raising=False)
    w_bad = w0_step.maybe_create(runner)
    assert w_bad is not None and w_bad.not_loaded is not None
    assert "expected 1 to 32" in w_bad.not_loaded[1]
