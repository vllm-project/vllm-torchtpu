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
"""q38 L6 lever clean (RBPAR port, runner/l6_carry_lean.py,
VLLM_TPU_L6_CARRY_LEAN). Host-only; CPU.

The stream tests drive the real ``_prepare_inputs`` / ``_modify_prev_results``
of ``Qwen38Runner`` or ``TPUModelRunner`` through decode_carry_fakes.Engine
three times from one seed: the upload path (carry off), carry with its stock
check and record, and carry with the lean check and record. All three must
leave ``_prepare_inputs`` with the same bytes, and the two carry runs must take
the same decisions (every decode_carry note, in order). The lockstep test
compares the recorded carry state field by field after every step, so the
in-place record is a stock record. The refusal tests apply every perturbation
of test_decode_carry.py to a state both checks accept and require the lean
check to refuse it too.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace as NS

import pytest

from tests.models.qwen4_exp.experimental.runner import steady_decode_fakes as sdf
from tests.runner import decode_carry_fakes as H
from tests.runner.test_decode_carry import PERTURB, SHAPES, VARIANTS
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.runner import decode_carry, l6_carry_lean
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

LEAN_KEYS = ("VLLM_TPU_L6_CARRY_LEAN", "VLLM_TPU_L6_CARRY_LEAN_CHECK")
CARRY_KEYS = (
    "VLLM_TPU_L6_DECODE_CARRY",
    "VLLM_TPU_L6_DECODE_CARRY_CHECK",
    "VLLM_TPU_L6_CHECK_STEPS",
)
STEPS = 40
STREAM_SHAPES = ("b1", "b3", "b7")
# Every batch change the carry refuses, then a remap (new draft-source rows:
# the stock check carries with rebuilt indices, the lean check hands it over).
CHANGES = {
    4: ("join",),
    7: ("swap",),
    9: ("partial",),
    11: ("nonspec",),
    13: ("leave",),
    15: ("skew",),
    17: ("flush",),
    19: ("skip",),
    21: ("discard",),
    23: ("remap",),
    26: ("pad",),
}
CHANGE_STEPS = 30
# Fields every record writes; src_tag is a process-unique id (compared to the
# consumed results' tag instead) and map_d / lean_step are the lever's own.
STATE_FIELDS = tuple(
    f for f in decode_carry.CarryState.__slots__ if f not in ("src_tag", "map_d", "lean_step")
)


@pytest.fixture
def env(monkeypatch):
    for k, v in sdf.SERVED_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("VLLM_TPU_STEADY_DECODE_METADATA", "0")
    monkeypatch.setenv("VLLM_TPU_POSTFWD_FUSED", "1")
    for k in CARRY_KEYS + LEAN_KEYS + (
        "VLLM_TPU_HD_REQVEC",
        "VLLM_TPU_STEADY_METADATA_REUSE",
        "VLLM_TPU_SEED_COPIES_LATE",
        "VLLM_TPU_HOST_TOKEN_LISTS",
    ):
        monkeypatch.delenv(k, raising=False)
    H.install_eager_programs(monkeypatch)
    decode_carry._reset_for_tests()
    l6_carry_lean._reset_for_tests()
    cur = {"step": -1}
    dc_notes: list[tuple[int, str]] = []
    lean_notes: list[tuple[int, str]] = []
    real_dc, real_lean = decode_carry._note, l6_carry_lean._note

    def dc_note(key):
        dc_notes.append((cur["step"], key))
        real_dc(key)

    def lean_note(key):
        lean_notes.append((cur["step"], key))
        real_lean(key)

    monkeypatch.setattr(decode_carry, "_note", dc_note)
    monkeypatch.setattr(l6_carry_lean, "_note", lean_note)

    def lever(carry: bool, lean: bool = False, check: int = 0, steps: int = 0):
        monkeypatch.setattr(decode_carry, "ENABLED", carry)
        monkeypatch.setattr(decode_carry, "CHECK_EVERY", 0)
        monkeypatch.setattr(decode_carry, "CHECK_STEPS", steps)
        monkeypatch.setattr(l6_carry_lean, "ENABLED", lean)
        monkeypatch.setattr(l6_carry_lean, "CHECK_EVERY", check)

    lever(False)

    def track(eng):
        cur["step"] = eng.n

    yield NS(
        lever=lever,
        dc_notes=dc_notes,
        lean_notes=lean_notes,
        track=track,
        cur=cur,
        mp=monkeypatch,
    )
    decode_carry._reset_for_tests()
    l6_carry_lean._reset_for_tests()


def by_step(notes) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for step, key in notes:
        out.setdefault(step, []).append(key)
    return out


def run_mode(env, mode, kind, nreq, steps, *, seed, events=None, hook=None, fast=False,
             check=0, check_steps=0):
    """One engine run: mode "upload" (carry off), "stock" (carry, lean off) or
    "lean" (carry and lean on). Returns digests, engine and both note logs."""
    env.lever(mode != "upload", lean=mode == "lean", check=check, steps=check_steps)
    env.dc_notes.clear()
    env.lean_notes.clear()
    decode_carry._reset_for_tests()
    l6_carry_lean._reset_for_tests()

    def on_step(eng):
        env.track(eng)
        if hook is not None:
            hook(eng)

    digests, eng = H.run(
        kind,
        nreq,
        steps,
        seed=seed,
        events=events,
        on_step=on_step,
        fast_token_substitution=fast,
    )
    return NS(d=digests, eng=eng, dc=list(env.dc_notes), lean=list(env.lean_notes))


def three(env, kind, nreq, steps, **kw):
    return tuple(run_mode(env, m, kind, nreq, steps, **kw) for m in ("upload", "stock", "lean"))


# ---------------------------------------------------------------- lean == stock in a stream


@pytest.mark.parametrize("shape", STREAM_SHAPES)
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_lean_matches_stock_over_random_rejections(env, variant, shape):
    kind, extra, fast = VARIANTS[variant]
    for k, v in extra.items():
        env.mp.setenv(k, v)
    seed = 100 + STREAM_SHAPES.index(shape) + 10 * sorted(VARIANTS).index(variant)
    up, st, ln = three(env, kind, SHAPES[shape], STEPS, seed=seed, fast=fast)
    assert H.first_difference(up.d, st.d) is None
    assert H.first_difference(st.d, ln.d) is None
    # The same decisions and reasons, step by step, and the same uploads.
    assert ln.dc == st.dc
    assert ln.eng.by == st.eng.by
    assert {s for s, k in st.dc if k == "carried"} == set(range(1, STEPS))
    # Step 0 has no state (stock check, stock record + stamp); every later step
    # is a lean accept recorded in place.
    lean = by_step(ln.lean)
    assert lean[0] == ["full", "stamp"], lean[0]
    for s in range(1, STEPS):
        assert lean[s] == ["fast", "inplace"], (s, lean[s])
    assert by_step(st.lean) == {}


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_lean_matches_stock_through_batch_changes(env, kind):
    up, st, ln = three(env, kind, 3, CHANGE_STEPS, seed=31, events=CHANGES)
    assert H.first_difference(up.d, st.d) is None
    assert H.first_difference(st.d, ln.d) is None
    assert ln.dc == st.dc
    assert ln.eng.by == st.eng.by
    dc, lean = by_step(st.dc), by_step(ln.lean)
    fast_steps = {s for s, keys in lean.items() if "fast" in keys}
    inplace_steps = {s for s, keys in lean.items() if "inplace" in keys}
    carried = {s for s, keys in dc.items() if "carried" in keys}
    # The lean check accepts only steps the stock check carries, and every
    # lean accept is recorded in place.
    assert fast_steps <= carried, sorted(fast_steps - carried)
    assert inplace_steps == fast_steps
    # Lean accepts are a subset of stock carries, so the bar is relative to
    # what the stock check carries in this stream (13 of 30 steps on the CPU
    # run j-72f592d1), with an absolute floor so the test cannot pass empty.
    assert len(fast_steps) >= max(3, len(carried) // 2), (
        sorted(fast_steps),
        sorted(carried),
    )
    # The remapped results (step 23's, consumed at 24): the mapping differs from
    # the recorded copy, so the lean check hands the step over and the stock
    # check carries it with rebuilt indices.
    assert "full" in lean[24] and "carried" in dc[24], (lean[24], dc[24])


# ---------------------------------------------------------------- in-place record == stock record


def _snapshot(st):
    return {f: H._b(getattr(st, f)) for f in STATE_FIELDS}


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_inplace_record_equals_a_stock_record(env, kind):
    """Two engines from one seed in lockstep, carry on in both, lean off in A
    and on in B. After every step the recorded states hold the same bytes in
    every stock field, including on the cold steps where a lean-accepted chunk
    falls back to the uploads and is still recorded in place."""
    events = {5: ("remap",), 9: ("swap",), 12: ("discard",), 15: ("join",)}
    steps = 24
    env.lever(True)
    a = H.Engine(kind, nreq=3, seed=41)
    b = H.Engine(kind, nreq=3, seed=41)
    seen = {}

    def after(eng, out, ev):
        r = eng.r
        st = r.__dict__.get("_l6_carry_state")
        pre = r._pre_async_results
        if st is None:
            seen[eng] = None
            return
        if st.step == decode_carry.step_seq(r):  # recorded this step
            assert st.src_tag == pre._l6_carry_tag
            assert st.map_same is False
        if eng is b:
            assert st.lean_step == -1
            assert st.map_d == dict(pre.req_id_to_index_copy)
            assert st.map_d is not pre.req_id_to_index_copy
        else:
            assert getattr(st, "map_d", None) is None
        seen[eng] = (st, _snapshot(st))

    a.after_prepare = after
    b.after_prepare = after

    def cold(eng):
        if eng.n == 18:
            eng.r.warmup_done = True
            eng.r._l6_carry_warm_keys = set()
        if eng.n == 21:
            eng.r.warmup_done = False

    prev_b = None
    inplace_cold = 0
    for _ in range(steps):
        n = a.n
        for eng, lean in ((a, False), (b, True)):
            env.mp.setattr(l6_carry_lean, "ENABLED", lean)
            cold(eng)
            env.track(eng)
            k0, d0 = len(env.lean_notes), len(env.dc_notes)
            eng.step(events.get(n, ()))
            if eng is b:
                lean_keys = [k for _, k in env.lean_notes[k0:]]
                dc_keys = [k for _, k in env.dc_notes[d0:]]
            else:
                assert len(env.lean_notes) == k0  # lean off in A
        sa, sb = seen[a], seen[b]
        assert (sa is None) == (sb is None), n
        if sa is None:
            prev_b = None
            continue
        assert sa[1] == sb[1], (n, [f for f in STATE_FIELDS if sa[1][f] != sb[1][f]])
        # B kept its state object exactly when it recorded in place.
        assert (sb[0] is prev_b) == ("inplace" in lean_keys), (n, lean_keys)
        if "inplace" in lean_keys and "why_cold" in dc_keys:
            inplace_cold += 1
        prev_b = sb[0]
    assert inplace_cold >= 2, inplace_cold


# ---------------------------------------------------------------- refusals


def _renamed_request(r, st, args):
    """The recorded request ids differ in one id that the previous results'
    rejected counts also carry (same count): only the id compare sees it."""
    ids = st.req_ids
    rec = r._l6_carry_rej
    st.req_ids = ("renamed",) + ids[1:]
    r._l6_carry_rej = (rec[0], rec[1], {**rec[2], "renamed": rec[2][ids[0]]})

    def undo():
        st.req_ids = ids
        r._l6_carry_rej = rec

    return undo


REFUSALS = {**PERTURB, "renamed_request": (_renamed_request, "batch")}


@pytest.mark.parametrize("name", sorted(REFUSALS))
@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_lean_refuses_every_stock_refusal(env, kind, name):
    """Each perturbation of test_decode_carry.py (and a renamed request),
    applied to a state both checks accept, makes the lean check refuse as the
    stock check does."""
    perturb, why = REFUSALS[name]
    seen = []
    _probe(env, kind, lambda r, st, args: perturb(r, st, args), seen)
    lean, stock, _ = seen[0]
    assert stock == (None, why), stock
    assert lean is None


def _extra_mapping_key(r, st, args):
    m = r._pre_async_results.req_id_to_index_copy
    m["not-in-batch"] = 99
    return lambda: m.pop("not-in-batch")


def _no_mapping_copy(r, st, args):
    old = st.map_d
    st.map_d = None
    return lambda: setattr(st, "map_d", old)


LEAN_ONLY = {"extra_mapping_key": _extra_mapping_key, "no_mapping_copy": _no_mapping_copy}


@pytest.mark.parametrize("name", sorted(LEAN_ONLY))
@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_lean_hands_over_what_only_the_stock_check_accepts(env, kind, name):
    """The lean check is stricter than the stock one, never looser: a mapping
    with an extra entry, or a state without the mapping copy, is accepted by
    the stock check (map_same True) and handed over by the lean check."""
    seen = []
    _probe(env, kind, LEAN_ONLY[name], seen)
    lean, stock, stock_map_same = seen[0]
    assert lean is None
    assert stock[1] == "" and stock[0] is not None and stock_map_same is True, (
        stock,
        stock_map_same,
    )


def _probe(env, kind, perturb, seen):
    """At step 3 (a state both checks accept), call the lean and the stock
    check under `perturb` and record (lean result, stock result, the stock
    state's map_same at that moment)."""
    real_fast, real_check = l6_carry_lean.fast, decode_carry._check

    def fast(*args):
        out = real_fast(*args)
        if env.cur["step"] == 3 and not seen:
            assert out is not None, "the lean check did not accept the control"
            # A lean accept sets map_same itself (before the stock check would).
            assert out.map_same is True
            assert out.lean_step == decode_carry.step_seq(args[0])
            assert real_check(*args) == (out, "")
            pargs = list(args)
            undo = perturb(pargs[0], out, pargs)
            try:
                lean_r = real_fast(*pargs)
                stock_r = real_check(*pargs)
                # Snapshot map_same now: lean and stock return the same
                # CarryState object, and later steps record into it in place.
                seen.append(
                    (lean_r, stock_r, getattr(stock_r[0], "map_same", None))
                )
            finally:
                undo()
            out = real_fast(*args)
            assert out is not None
        return out

    env.mp.setattr(l6_carry_lean, "fast", fast)
    env.lever(True, lean=True)
    H.run(kind, 3, 5, seed=11, on_step=env.track)
    assert seen, "the perturbed check never ran"


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_lean_reads_the_tag_without_assigning(env, kind):
    """An untagged previous result is never the recorded one: the lean check
    accepts it and leaves it untagged (the record tags it)."""
    seen = []

    def untag(r, st, args):
        pre = r._pre_async_results
        t = pre.__dict__.pop("_l6_carry_tag")
        return lambda: setattr(pre, "_l6_carry_tag", t)

    real_fast = l6_carry_lean.fast

    def fast(*args):
        out = real_fast(*args)
        if env.cur["step"] == 3 and not seen:
            pre = args[0]._pre_async_results
            decode_carry.tag(pre)
            undo = untag(args[0], out, args)
            try:
                seen.append((real_fast(*args), "_l6_carry_tag" in pre.__dict__))
            finally:
                undo()
        return out

    env.mp.setattr(l6_carry_lean, "fast", fast)
    env.lever(True, lean=True)
    H.run(kind, 3, 5, seed=12, on_step=env.track)
    lean, tagged = seen[0]
    assert lean is not None
    assert tagged is False


# ---------------------------------------------------------------- CHECK mode


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_check_mode_agrees_on_every_lean_accept(env, kind):
    events = {6: ("swap",), 10: ("remap",)}
    up, st, ln = three(env, kind, 3, 20, seed=51, events=events, check=1)
    assert H.first_difference(up.d, ln.d) is None
    assert ln.dc == st.dc
    keys = [k for _, k in ln.lean]
    assert keys.count("check") == keys.count("fast") >= 10
    assert "mismatch" not in keys


def test_check_mode_cadence(env):
    ln = run_mode(env, "lean", "qwen38", 3, 20, seed=52, check=3)
    keys = [k for _, k in ln.lean]
    assert keys.count("fast") == 19
    assert keys.count("check") == 19 // 3


def test_check_steps_bounds_the_lean_check(env):
    ln = run_mode(env, "lean", "qwen38", 3, 12, seed=53, check=1, check_steps=5)
    keys = [k for _, k in ln.lean]
    # Lean accepts at steps 1..4 are worker steps 2..5 (the counter starts at 1).
    assert keys.count("fast") == 11
    assert keys.count("check") == 4


@pytest.mark.parametrize("check", [0, 1])
def test_check_mode_catches_a_wrong_lean_accept(env, check):
    """At step 6 the host count of one request is skewed (the stock check
    refuses: why_seq) and the lean check is forced to accept anyway. Without
    CHECK the outputs go wrong; with CHECK the stock result is used, one ERROR
    is logged and the lean form is off for the rest of the process."""
    events = {6: ("skew",)}
    errors = []
    env.mp.setattr(
        l6_carry_lean.logger, "error", lambda fmt, *a: errors.append(fmt % a)
    )
    real_fast = l6_carry_lean.fast

    def wrong(*args):
        out = real_fast(*args)
        if env.cur["step"] == 6:
            assert out is None  # the lean test itself refuses the skew
            r = args[0]
            st = r._l6_carry_state
            st.map_same = True
            st.lean_step = decode_carry.step_seq(r)
            return st
        return out

    up = run_mode(env, "upload", "qwen38", 3, 12, seed=54, events=events)
    st = run_mode(env, "stock", "qwen38", 3, 12, seed=54, events=events)
    env.mp.setattr(l6_carry_lean, "fast", wrong)
    ln = run_mode(env, "lean", "qwen38", 3, 12, seed=54, events=events, check=check)
    if not check:
        assert H.first_difference(up.d, ln.d) is not None
        return
    assert H.first_difference(up.d, ln.d) is None
    assert ln.dc == st.dc
    lean = by_step(ln.lean)
    assert "mismatch" in lean[6], lean[6]
    assert ln.eng.r._l6_clean_off is True
    # Off for the process: no lean check after step 6 (stamps continue).
    for s in range(7, 12):
        assert set(lean.get(s, [])) <= {"stamp"}, (s, lean.get(s))
    assert len(errors) == 1 and "CHECK mismatch (stock check gave seq" in errors[0], errors


# ---------------------------------------------------------------- lever off


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_lever_off_runs_no_lean_code(env, kind):
    def boom(*a, **k):
        raise AssertionError("l6_carry_lean ran with the lever off")

    for fn in ("fast", "check", "record", "stamp"):
        env.mp.setattr(l6_carry_lean, fn, boom)
    states = []
    ln = run_mode(
        env,
        "stock",
        kind,
        3,
        16,
        seed=61,
        events={4: ("join",), 7: ("swap",), 11: ("remap",)},
        hook=lambda eng: states.append(eng.r.__dict__.get("_l6_carry_state")),
    )
    assert ln.lean == []
    assert any(s is not None for s in states)
    for s in states:
        if s is not None:
            assert getattr(s, "map_d", None) is None
            assert getattr(s, "lean_step", None) is None


# ---------------------------------------------------------------- hooks, engagement, registration


def test_hooks():
    src_begin = inspect.getsource(decode_carry.begin)
    assert "(_carry_lean.check if _carry_lean.on(runner) else _check)(" in src_begin
    src_rec = inspect.getsource(decode_carry._record)
    assert "if _carry_lean.on(runner) and _carry_lean.record(" in src_rec
    assert "_carry_lean.stamp(runner, st)" in src_rec
    assert {"map_d", "lean_step"} <= set(decode_carry.CarryState.__slots__)
    assert decode_carry._carry_lean is l6_carry_lean
    # Both runner classes reach the hooks: begin from each _prepare_inputs,
    # _record through the inherited _postfwd_fused_prepare.
    for cls in (Qwen38Runner, TPUModelRunner):
        assert "_decode_carry.begin(" in inspect.getsource(cls._prepare_inputs), cls
    assert "_postfwd_fused_prepare" not in Qwen38Runner.__dict__
    assert "_decode_carry.fused_prepare(" in inspect.getsource(
        TPUModelRunner._postfwd_fused_prepare
    )


def test_engagement_line(env):
    lines = []
    clock = {"t": 10**12}
    env.mp.setattr(l6_carry_lean, "time", NS(monotonic_ns=lambda: clock["t"]))
    env.mp.setattr(l6_carry_lean.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    env.mp.setattr(l6_carry_lean, "CHECK_EVERY", 2)
    l6_carry_lean._note("fast")
    assert lines == ["L6 CARRY_LEAN (q38): on (VLLM_TPU_L6_CARRY_LEAN=1, check every 2)"]
    l6_carry_lean._note("full")
    l6_carry_lean._note("inplace")
    assert len(lines) == 1, lines
    clock["t"] += 20_000_000_000
    l6_carry_lean._note("stamp")
    assert lines[1] == (
        "L6 CARRY_LEAN (q38): fast=1 full=1 inplace=1 stamp=1 check=0 mismatch=0"
    ), lines


def test_registration_and_defaults(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    for name in LEAN_KEYS:
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in _TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_L6_CARRY_LEAN is False
    assert envs.VLLM_TPU_L6_CARRY_LEAN_CHECK == 0
    monkeypatch.setenv("VLLM_TPU_L6_CARRY_LEAN", "1")
    monkeypatch.setenv("VLLM_TPU_L6_CARRY_LEAN_CHECK", "4")
    assert envs.VLLM_TPU_L6_CARRY_LEAN is True
    assert envs.VLLM_TPU_L6_CARRY_LEAN_CHECK == 4
    monkeypatch.setenv("VLLM_TPU_L6_CARRY_LEAN_CHECK", "-1")
    with pytest.raises(ValueError):
        envs.VLLM_TPU_L6_CARRY_LEAN_CHECK
