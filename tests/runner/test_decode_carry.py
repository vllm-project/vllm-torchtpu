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
"""q38 L6 lever carry (RBPAR port, runner/decode_carry.py,
VLLM_TPU_L6_DECODE_CARRY). Host-only; CPU.

Most tests drive the real ``_prepare_inputs`` / ``_modify_prev_results`` of
``Qwen38Runner`` or ``TPUModelRunner`` through the engine in
decode_carry_fakes.py, once with the lever off (the upload path) and once with
it on, from the same seed, and compare every output that leaves
``_prepare_inputs`` for the device byte for byte: seq_lens, positions, the
substituted input ids and drafts, query_start_loc, the request distributions,
the substitution / logits indices, the spec metadata and every per-layer
attention-metadata field (block tables included). Ported from the private
branch's tests_oxpd/q38_l6/test_l6_decode_carry.py (3b7cd58eaf); the l6_ab
window tests became uniform-switch tests (this tree has no l6_ab).
"""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from tests.models.qwen4_exp.experimental.runner import steady_decode_fakes as sdf
from tests.runner import decode_carry_fakes as H
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.runner import decode_carry
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

KEYS = (
    "VLLM_TPU_L6_DECODE_CARRY",
    "VLLM_TPU_L6_DECODE_CARRY_CHECK",
    "VLLM_TPU_L6_CHECK_STEPS",
)
STEPS = 40
STEADY = {
    "VLLM_TPU_STEADY_DECODE_METADATA": "1",
    "VLLM_TPU_STEADY_METADATA_REUSE": "1",
}
# name: (runner class, extra env for both runs, fast token substitution)
VARIANTS = {
    "qwen38_served": ("qwen38", {}, False),
    "qwen38_steady_reuse": ("qwen38", STEADY, False),
    "qwen38_steady_reuse_fastsub": ("qwen38", STEADY, True),
    "qwen38_no_zero_pad": ("qwen38", {"VLLM_TPU_ZERO_PADDED_SEQ_LENS": "0"}, False),
    "base": ("base", {}, False),
}
# name: number of requests (token padding 16 / 16 / 16 exact / 32)
SHAPES = {"b1": 1, "b3": 3, "b4_exact_bucket": 4, "b7": 7}


@pytest.fixture
def env(monkeypatch):
    for k, v in sdf.SERVED_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("VLLM_TPU_STEADY_DECODE_METADATA", "0")
    monkeypatch.setenv("VLLM_TPU_POSTFWD_FUSED", "1")
    for k in KEYS + (
        "VLLM_TPU_HD_REQVEC",
        "VLLM_TPU_STEADY_METADATA_REUSE",
        "VLLM_TPU_SEED_COPIES_LATE",
        "VLLM_TPU_HOST_TOKEN_LISTS",
    ):
        monkeypatch.delenv(k, raising=False)
    H.install_eager_programs(monkeypatch)
    decode_carry._reset_for_tests()
    monkeypatch.setattr(decode_carry, "ENABLED", False)
    monkeypatch.setattr(decode_carry, "CHECK_EVERY", 0)
    monkeypatch.setattr(decode_carry, "CHECK_STEPS", 0)
    notes: list[tuple[int, str]] = []
    cur = {"step": -1}
    real_note = decode_carry._note

    def note(key):
        notes.append((cur["step"], key))
        real_note(key)

    monkeypatch.setattr(decode_carry, "_note", note)

    def lever(on: bool, check: int = 0, steps: int = 0):
        monkeypatch.setattr(decode_carry, "ENABLED", on)
        monkeypatch.setattr(decode_carry, "CHECK_EVERY", check)
        monkeypatch.setattr(decode_carry, "CHECK_STEPS", steps)

    def track(eng):
        cur["step"] = eng.n

    yield NS(lever=lever, notes=notes, track=track, cur=cur, monkeypatch=monkeypatch)
    decode_carry._reset_for_tests()


def decisions(notes) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for step, key in notes:
        out.setdefault(step, set()).add(key)
    return out


def carried_steps(notes) -> set[int]:
    return {s for s, k in notes if k == "carried"}


def both(
    env,
    kind,
    nreq,
    steps,
    *,
    seed,
    events=None,
    check=0,
    check_steps=0,
    carry_hook=None,
    fast=False,
):
    """(base digests, base engine, carry digests, carry engine): the same
    engine run with the lever off and with it on."""
    env.lever(False)
    base, beng = H.run(
        kind, nreq, steps, seed=seed, events=events, fast_token_substitution=fast
    )
    env.lever(True, check=check, steps=check_steps)
    env.notes.clear()

    def on_step(eng):
        env.track(eng)
        if carry_hook is not None:
            carry_hook(eng)

    carry, ceng = H.run(
        kind,
        nreq,
        steps,
        seed=seed,
        events=events,
        on_step=on_step,
        fast_token_substitution=fast,
    )
    return base, beng, carry, ceng


# ---------------------------------------------------------------- carry == upload path


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_carry_matches_upload_path_over_random_rejections(env, variant, shape):
    kind, extra, fast = VARIANTS[variant]
    for k, v in extra.items():
        env.monkeypatch.setenv(k, v)
    seed = sorted(SHAPES).index(shape) + 10 * sorted(VARIANTS).index(variant)
    base, beng, carry, ceng = both(env, kind, SHAPES[shape], STEPS, seed=seed, fast=fast)
    assert H.first_difference(base, carry) is None
    # Every step after the first carries (steady decode, random rejections).
    assert carried_steps(env.notes) == set(range(1, STEPS))
    for s in range(1, STEPS):
        # The upload path uploads input_ids / positions / seq_lens every step;
        # a carried step uploads none of them and reuses the unchanged
        # request-distribution upload.
        assert [beng.by[s][k] for k in ("input_ids", "positions", "seq_lens")] == [
            1,
            1,
            1,
        ], (s, beng.by[s])
        assert ceng.by[s] == {"input_ids": 0, "positions": 0, "seq_lens": 0, "comb": 0}, (
            s,
            ceng.by[s],
        )
        assert beng.by[s]["comb"] == (0 if fast else 1), (s, beng.by[s])
    if extra.get("VLLM_TPU_STEADY_DECODE_METADATA") == "1":
        # STEADY_DECODE_METADATA ran next to the carry (and without it).
        assert ceng.r._steady_decode_cache.hits > 0
        assert beng.r._steady_decode_cache.hits > 0


def test_rejections_vary_in_the_run(env):
    """The comparison above is not vacuous: rejected counts 0..K all occur and
    the corrected device seq_lens differ from the optimistic host values."""
    env.lever(True)
    eng = H.Engine("qwen38", nreq=3, seed=5)
    r = eng.r
    seen, diffs = set(), 0
    for _ in range(STEPS):
        env.track(eng)
        d = eng.step()
        diffs += d["ctx.seq_lens"] != H._b(r.seq_lens_cpu[: r.num_reqs_max_model_len])
        seen.update(r._pre_async_results.spec_decode_num_rejected_tokens[:3].tolist())
    assert seen == set(range(H.K + 1)), seen
    assert diffs >= STEPS // 2, diffs
    assert carried_steps(env.notes) == set(range(1, STEPS))


# ---------------------------------------------------------------- refusals in a run

# name: (event at step 6, refusal reason at step 6, first carried step after)
EVENTS = {
    "request_joins": ("join", "batch", 8),
    "request_leaves": ("leave", "batch", 7),
    "reorder": ("swap", "batch", 7),
    "partial_prefill": ("partial", "batch", 8),
    "non_spec_step": ("nonspec", "batch", 8),
    "padding_change": ("pad", "batch", 8),
    "host_count_skew": ("skew", "seq", 7),
    "results_flushed": ("flush", "pre", 8),
    "skipped_worker_step": ("skip", "stale", 7),
}


@pytest.mark.parametrize("name", sorted(EVENTS))
@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_host_check_refuses_each_change(env, kind, name):
    event, why, resumed = EVENTS[name]
    base, _, carry, _ = both(env, kind, 3, 14, seed=7, events={6: (event,)})
    assert H.first_difference(base, carry) is None
    d = decisions(env.notes)
    assert all("carried" in d[s] for s in range(1, 6))
    assert "carried" not in d[6] and "uploaded" in d[6], d[6]
    assert "why_" + why in d[6], d[6]
    assert all("carried" in d[s] for s in range(resumed, 14)), {
        s: d.get(s) for s in range(6, 14)
    }


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_discarded_request_is_refused_by_the_mapping(env, kind):
    base, _, carry, _ = both(env, kind, 3, 14, seed=8, events={6: ("discard",)})
    assert H.first_difference(base, carry) is None
    d = decisions(env.notes)
    assert "carried" in d[6]
    assert "why_map" in d[7] and "carried" not in d[7], d[7]
    assert all("carried" in d[s] for s in range(9, 14))


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_new_source_positions_rebuild_the_indices(env, kind):
    """The previous results put requests at other draft-source rows: the carry
    still holds (same host counts) but the subtraction and substitution
    indices are rebuilt, not reused. Three remaps, so that equal rejected
    counts across the rotated rows cannot hide a stale index."""
    events = {6: ("remap",), 9: ("remap",), 11: ("remap",)}
    base, _, carry, _ = both(env, kind, 3, 14, seed=9, events=events)
    assert H.first_difference(base, carry) is None
    assert carried_steps(env.notes) == set(range(1, 14))


# ---------------------------------------------------------------- each host check, alone


def _perturbations():
    def stale(r, st, args):
        st.step -= 1
        return lambda: setattr(st, "step", st.step + 1)

    def rej_step(r, st, args):
        rec = r._l6_carry_rej
        r._l6_carry_rej = (rec[0] - 1, rec[1], rec[2])
        return lambda: setattr(r, "_l6_carry_rej", rec)

    def rej_tag(r, st, args):
        rec = r._l6_carry_rej
        r._l6_carry_rej = (rec[0], rec[1] + 1000, rec[2])
        return lambda: setattr(r, "_l6_carry_rej", rec)

    def rej_missing(r, st, args):
        rec = r._l6_carry_rej
        r._l6_carry_rej = (
            rec[0],
            rec[1],
            {k: v for k, v in rec[2].items() if k != st.req_ids[0]},
        )
        return lambda: setattr(r, "_l6_carry_rej", rec)

    def pre_same(r, st, args):
        pre = r._pre_async_results
        old = pre._l6_carry_tag
        pre._l6_carry_tag = st.src_tag
        return lambda: setattr(pre, "_l6_carry_tag", old)

    def positions(r, st, args):
        r.positions_np[0] += 1
        return lambda: r.positions_np.__setitem__(0, r.positions_np[0] - 1)

    def positions_pad(r, st, args):
        t = st.total
        r.positions_np[t] += 7
        return lambda: r.positions_np.__setitem__(t, r.positions_np[t] - 7)

    def seq_pad(r, st, args):
        n = len(st.req_ids)
        old = int(r.seq_lens_np[n])
        r.seq_lens_np[n] = old + 7
        return lambda: r.seq_lens_np.__setitem__(n, old)

    def seq_count(r, st, args):
        st.S[0] += 1
        return lambda: st.S.__setitem__(0, st.S[0] - 1)

    def unmapped(r, st, args):
        m = r._pre_async_results.req_id_to_index_copy
        rid = st.req_ids[0]
        v = m.pop(rid)
        return lambda: m.__setitem__(rid, v)

    def postfwd_off(r, st, args):
        os.environ["VLLM_TPU_POSTFWD_FUSED"] = "0"
        return lambda: os.environ.__setitem__("VLLM_TPU_POSTFWD_FUSED", "1")

    def pcp(r, st, args):
        r._pcp_enabled = True
        return lambda: setattr(r, "_pcp_enabled", False)

    def pcp_manager(r, st, args):
        r.pcp_manager = object()
        return lambda: setattr(r, "pcp_manager", None)

    def mrope(r, st, args):
        r.uses_mrope = True
        return lambda: setattr(r, "uses_mrope", False)

    def second_chunk(r, st, args):
        args[1] = 1
        return lambda: None

    def shape(r, st, args):
        ids = st.input_ids
        st.input_ids = ids[:-1]
        return lambda: setattr(st, "input_ids", ids)

    def nsched(r, st, args):
        b = st.nsched_b
        st.nsched_b = b[::-1] + b"x"
        return lambda: setattr(st, "nsched_b", b)

    def req_order(r, st, args):
        ids = st.req_ids
        st.req_ids = ids[::-1]
        return lambda: setattr(st, "req_ids", ids)

    return {
        "stale": (stale, "stale"),
        "rej_step": (rej_step, "rej"),
        "rej_tag": (rej_tag, "rej"),
        "rej_missing": (rej_missing, "rej"),
        "pre_not_advanced": (pre_same, "pre"),
        "positions": (positions, "pos"),
        "positions_padding": (positions_pad, "pad"),
        "seq_lens_padding": (seq_pad, "pad"),
        "seq_lens_advance": (seq_count, "seq"),
        "unmapped_request": (unmapped, "map"),
        "postfwd_off": (postfwd_off, "config"),
        "pcp": (pcp, "config"),
        "pcp_manager": (pcp_manager, "config"),
        "mrope": (mrope, "config"),
        "second_chunk": (second_chunk, "chunk"),
        "shape": (shape, "shape"),
        "scheduled_tokens": (nsched, "batch"),
        "request_order": (req_order, "batch"),
    }


PERTURB = _perturbations()


@pytest.mark.parametrize("name", sorted(PERTURB))
@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_each_host_check_refuses_alone(env, kind, name):
    perturb, why = PERTURB[name]
    real = decode_carry._check
    seen = []

    def check(*args):
        args = list(args)
        control = real(*args)
        if env.cur["step"] == 3 and not seen:
            st = control[0]
            assert st is not None, f"control did not carry: {control[1]}"
            undo = perturb(args[0], st, args)
            try:
                seen.append(real(*args))
            finally:
                undo()
        return control

    env.monkeypatch.setattr(decode_carry, "_check", check)
    env.lever(True)
    H.run(kind, 3, 5, seed=11, on_step=env.track)
    assert seen, "the perturbed check never ran"
    st, reason = seen[0]
    assert st is None and reason == why, (st, reason)


# ---------------------------------------------------------------- lever off


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_lever_off_runs_no_carry_code(env, kind):
    def boom(*a, **k):
        raise AssertionError("decode_carry ran with the lever off")

    for fn in (
        "begin",
        "begin_step",
        "_check",
        "fused_prepare",
        "record_rejected",
        "reuse_upload",
        "late_upload",
        "end",
        "precompile",
    ):
        env.monkeypatch.setattr(decode_carry, fn, boom)
    events = {4: ("join",), 7: ("swap",), 9: ("partial",), 11: ("nonspec",), 13: ("leave",)}
    env.lever(False)
    _, eng = H.run(kind, 3, 16, seed=12, events=events)
    # The upload path: input_ids, positions, seq_lens and the request
    # distribution, every step.
    for s in range(16):
        assert eng.by[s] == {"input_ids": 1, "positions": 1, "seq_lens": 1, "comb": 1}, (
            s,
            eng.by[s],
        )
    assert "_l6_carry_rej" not in eng.r.__dict__
    assert "_l6_carry_state" not in eng.r.__dict__
    assert env.notes == []


# ---------------------------------------------------------------- _modify_prev_results hook


@pytest.mark.parametrize("kind", ["qwen38", "base"])
def test_modify_prev_results_records_the_consumed_rejections(env, kind):
    """The hook in each class's _modify_prev_results records, stamped with the
    step, the per-request rejected count of the results it rolled back
    (1 + drafts - sampled), and nothing for a discarded request."""
    env.lever(True)
    eng = H.Engine(kind, nreq=3, seed=13)
    events = {4: ("discard",), 8: ("flush",)}
    for _ in range(12):
        n = eng.n
        eng.step(events.get(n, ()))
        rec = eng.r._l6_carry_rej
        if n == 8:
            # Flushed results: nothing rolled back, nothing recorded.
            assert rec[0] == decode_carry.step_seq(eng.r) - 1, (n, rec)
            continue
        assert rec[0] == decode_carry.step_seq(eng.r), (n, rec)
        assert rec[2] == eng.consumed, (n, rec[2], eng.consumed)
        if n == 5:
            assert len(rec[2]) == 2, rec[2]  # the discarded request is absent


# ---------------------------------------------------------------- CHECK mode


def test_check_mode_compares_every_carried_step(env):
    base, _, carry, _ = both(env, "qwen38", 3, 20, seed=14, check=1)
    assert H.first_difference(base, carry) is None
    keys = [k for _, k in env.notes]
    assert keys.count("checked") == keys.count("carried") == 19
    assert "mismatch" not in keys


@pytest.mark.parametrize("check", [0, 1])
def test_check_mode_catches_a_corrupted_carry(env, check):
    """A device tensor the carry holds is changed behind its back (as an
    in-place write by a consumer would). Without CHECK the outputs go wrong;
    with CHECK the step takes the upload path's values and the carry restarts."""

    def corrupt(eng):
        if eng.n == 10:
            st = eng.r._l6_carry_state
            st.seq_lens = st.seq_lens + 1

    base, _, carry, _ = both(env, "qwen38", 3, 14, seed=15, check=check, carry_hook=corrupt)
    d = decisions(env.notes)
    if not check:
        assert H.first_difference(base, carry) is not None
        return
    assert H.first_difference(base, carry) is None
    assert "mismatch" in d[10] and "carried" not in d[10], d[10]
    assert "why_nostate" in d[11]
    assert all("carried" in d[s] for s in (12, 13))


def test_check_steps_bounds_the_check_window(env):
    lines = []
    env.monkeypatch.setattr(
        decode_carry.logger, "info", lambda fmt, *a: lines.append(fmt % a)
    )
    base, _, carry, _ = both(env, "qwen38", 3, 12, seed=16, check=1, check_steps=5)
    assert H.first_difference(base, carry) is None
    keys = [k for _, k in env.notes]
    # Carried steps 1..4 are worker steps 2..5 (the counter starts at 1).
    assert keys.count("checked") == 4 and keys.count("carried") == 11
    closed = [ln for ln in lines if "CHECK window closed" in ln]
    assert closed == [
        "q38 L6 CHECK window closed after 5 worker steps (VLLM_TPU_L6_CHECK_STEPS)"
    ]


# ---------------------------------------------------------------- warmup / cold shapes


def test_serving_never_compiles_a_carry_shape_and_precompile_warms_all(env):
    compiled = []

    def recorder(step_delta, *args):
        compiled.append((step_delta, tuple((tuple(a.shape), a.dtype) for a in args)))
        return H.eager_carry(step_delta, *args)

    env.monkeypatch.setattr(decode_carry, "carry_fused", recorder)
    state = {}

    def hook(eng):
        r = eng.r
        if eng.n == 3:  # warmup over; no carry shape is warm
            r.warmup_done = True
            r._l6_carry_warm_keys = set()
        if eng.n == 6:
            compiled.clear()
            state["n"] = decode_carry.precompile(r)
            state["fused_keys"] = set(r._postfwd_warm_keys)

    base, _, carry, _ = both(env, "qwen38", 3, 10, seed=17, carry_hook=hook)
    assert H.first_difference(base, carry) is None
    d = decisions(env.notes)
    assert all("why_cold" in d[s] and "carried" not in d[s] for s in (3, 4, 5))
    assert state["n"] == len(state["fused_keys"]) >= 1
    pre = compiled[: state["n"]]
    assert {k for _, k in pre} == state["fused_keys"]
    assert {s for s, _ in pre} == {H.STRIDE}
    assert all("carried" in d[s] for s in range(6, 10))


# ---------------------------------------------------------------- mamba index reuse


def _mamba_runner():
    runner = MagicMock(spec=TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.max_num_reqs = 4
    runner._mamba_slot_stride = 1
    runner._mamba_offset_seeded = set()
    runner._unfenced_h2d_sources = []
    runner._free_h2d_sources = {}
    runner._registered_h2d_sources = set()
    runner._h2d_reuse = {}
    runner.input_batch = MagicMock()
    for fn in (
        TPUModelRunner._init_mamba_slot_pool,
        TPUModelRunner._build_mamba_state_indices,
        TPUModelRunner._upload_unless_unchanged,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))
    runner._init_mamba_slot_pool(5)
    return runner


def _set_batch(runner, req_ids):
    runner.requests = {rid: object() for rid in req_ids}
    runner.input_batch.req_ids = list(req_ids)
    runner.input_batch.req_id_to_index = {r: i for i, r in enumerate(req_ids)}


def test_mamba_state_indices_reuse_the_upload_while_unchanged(env):
    runner = _mamba_runner()
    slot = "l6_mamba_state_indices"
    with H.Uploads({}) as up:
        _set_batch(runner, ["a", "b"])
        a1 = runner._build_mamba_state_indices(0, 2, 4, reuse_slot=slot)
        n1 = up.n
        a2 = runner._build_mamba_state_indices(0, 2, 4, reuse_slot=slot)
        assert a2 is a1 and up.n == n1
        stock = runner._build_mamba_state_indices(0, 2, 4)
        assert torch.equal(stock.cpu(), a1.cpu())
        _set_batch(runner, ["b", "a"])
        a3 = runner._build_mamba_state_indices(0, 2, 4, reuse_slot=slot)
        assert a3 is not a1
        assert torch.equal(a3.cpu(), runner._build_mamba_state_indices(0, 2, 4).cpu())
        assert a3.tolist()[:2] == a1.tolist()[1::-1]
    c = decode_carry._COUNTS
    assert c["mamba_uploaded"] == 2 and c["mamba_reused"] == 1, c


# ---------------------------------------------------------------- hooks, engagement, registration


def test_hooks_in_both_runner_classes():
    for cls in (TPUModelRunner, Qwen38Runner):
        prep = inspect.getsource(cls._prepare_inputs)
        for needle in (
            "_decode_carry.begin(",
            "if l6 is not None and l6.carry is not None:",
            "l6.carry.map_same",
            "l6.carry.qsl_dev",
            'reuse_slot="l6_mamba_state_indices" if l6 is not None else None',
            '"l6_comb_request_distribution"',
            "l6=l6,",
            "_decode_carry.late_upload(self, l6)",
            "l6.subst_out",
            "_decode_carry.end(self, l6)",
        ):
            assert needle in prep, (cls.__name__, needle)
        mod = inspect.getsource(cls._modify_prev_results)
        assert "carry_rej[req_id] = n_placeholder - len(sampled_ids)" in mod, cls
        assert "_decode_carry.record_rejected(" in mod, cls
        assert "_decode_carry.begin_step(self)" in inspect.getsource(cls.execute_model)
    src = inspect.getsource(TPUModelRunner.capture_model)
    tail = src[src.index("self._warmup_spec_decode()") :]
    assert tail.index("if _decode_carry.ENABLED:") < tail.index(
        "_decode_carry.precompile(self)"
    )
    assert "_decode_carry.fused_prepare(" in inspect.getsource(
        TPUModelRunner._postfwd_fused_prepare
    )


def test_engagement_line(env):
    lines = []
    clock = {"t": 10**12}
    env.monkeypatch.setattr(
        decode_carry, "time", NS(monotonic_ns=lambda: clock["t"])
    )
    env.monkeypatch.setattr(
        decode_carry.logger, "info", lambda fmt, *a: lines.append(fmt % a)
    )
    env.lever(True)
    H.run("qwen38", 3, 6, seed=18, on_step=env.track)
    assert lines == [
        "L6 DECODE_CARRY (q38): on (VLLM_TPU_L6_DECODE_CARRY=1, check every 0, "
        "check steps 0)"
    ], lines
    clock["t"] += 20_000_000_000
    decode_carry._note("carried")
    assert len(lines) == 2, lines
    line = lines[1]
    assert line.startswith("L6 DECODE_CARRY (q38): carried=6 uploaded=1 "), line
    for kv in ("why_nostate=1", "comb_reused=5", "comb_uploaded=1", "mismatch=0"):
        assert kv in line.split(), (kv, line)


def test_registration_and_defaults(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in _TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_L6_DECODE_CARRY is False
    assert envs.VLLM_TPU_L6_DECODE_CARRY_CHECK == 0
    assert envs.VLLM_TPU_L6_CHECK_STEPS == 0
    monkeypatch.setenv("VLLM_TPU_L6_DECODE_CARRY", "1")
    monkeypatch.setenv("VLLM_TPU_L6_DECODE_CARRY_CHECK", "4")
    assert envs.VLLM_TPU_L6_DECODE_CARRY is True
    assert envs.VLLM_TPU_L6_DECODE_CARRY_CHECK == 4
