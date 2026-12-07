# SPDX-License-Identifier: Apache-2.0
"""q38 L6-MK levers mkctx (D14 driver whole-step call trims) and mkthin (torch_tpu
single-partition
thin dispatch): bitwise equality with the stock path over random served-shaped streams,
A/B
windows, CHECK modes, refusals, registration (runner/l6_mk.py). CDK CPU pod only."""

from __future__ import annotations

import contextlib
import hashlib
import os
import random
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest
import torch

from vllm_torchtpu.core import l6_ab
from vllm_torchtpu.runner import l6_mk


def digest(obj: Any) -> str:
    return hashlib.sha1(repr(obj).encode()).hexdigest()[:16]


def _l6_begin() -> None:
    from vllm_torchtpu.core import l6_ab

    l6_ab.begin_step()


# --------------------------------------------------------------------------------------
BUCKETS = (8, 16, 24, 32, 48, 64, 96)


class _FakeProg:
    def __init__(self, name: str, rec: list):
        self.name, self.rec = name, rec

    def __call__(self, input_ids=None, positions=None, **kw):
        from vllm.compilation import backends
        from vllm.config import vllm as vcfg

        cfg = vcfg._current_vllm_config
        self.rec.append(
            (
                self.name,
                backends.model_tag,
                getattr(cfg, "label", repr(cfg)),
                int(input_ids.sum()),
                tuple(sorted(kw)),
            )
        )
        return input_ids.float() * 2 + positions.float()


class _FakeWholeModule:
    def __init__(self, rec: list):
        self.rec = rec

    def check_gdn_meta_shared(self):
        self.rec.append(("gdn_meta_check",))

    def log_union_stats(self, n):
        self.rec.append(("union_stats", n))


def make_driver(
    drv: Any,
    rec: list,
    check_left: int = 0,
    wholecheck_left: int = 0,
    noaot: bool = False,
):
    d = drv.Qwen38SegmentDriver.__new__(drv.Qwen38SegmentDriver)
    d.whole = True
    d.buckets = BUCKETS
    d.whole_program = _FakeProg("whole", rec)
    d.program = _FakeProg("seg", rec)
    d.whole_above, d.whole_dry = "stock", False
    d.whole_max_rows, d.whole_cap = 64, 4096
    d.stats, d.counters, d.seq, d.mk_calls, d.whole_calls = {}, {}, 0, 0, 0
    d.sab = None
    d.segx_left = 0
    d.h0check_left = 0
    d.warm = False
    d.sync = False
    d.noaot = noaot
    d._whole_checked = True
    d.cfg = NS(label="seg_cfg")
    d.whole_cfg = NS(label="whole_cfg")
    d.whole_module = _FakeWholeModule(rec)
    d._log_gdn_meta = lambda: None
    d.check_left = check_left
    d.shadow = object() if check_left else None
    d.check_rows = (16, 32)
    d.check_warm = set()
    d.wholecheck_left = wholecheck_left
    d.whole_shadow = object() if wholecheck_left else None
    d.wholecheck_rows = (24, 48)
    d.wholecheck_warm = set()

    def shadow_step(runner, input_ids, positions, kw, check_real, n_req):
        d.check_left -= 1
        rec.append(("shadow", bool(check_real), n_req, int(input_ids.shape[0])))
        return input_ids.float() - 1

    def whole_shadow_step(runner, input_ids, positions, kw, rows, real, n_req):
        d.wholecheck_left -= 1
        rec.append(("wshadow", rows, bool(real), n_req))
        return input_ids.float() + 1

    d._shadow_step = shadow_step
    d._whole_shadow_step = whole_shadow_step
    return d


def mkctx_stream(
    seed: int,
    steps: int = 400,
    check_left: int = 3,
    wholecheck_left: int = 3,
    noaot: bool = False,
    l6_steps: bool = True,
    counts: dict | None = None,
):
    """Run a random stream through the driver; returns (trace, rec, final state) for a
    digest.
    `counts` (if given) receives the number of _real_traffic / _whole_eligible
    evaluations."""
    base_drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.driver"
    )
    drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver"
    )

    rng = random.Random(seed)
    rec: list = []
    d = make_driver(drv, rec, check_left, wholecheck_left, noaot)
    cell = {"n": 1}
    orig_inspect = base_drv.MegakernelDriver.__dict__["_inspect_step_detail"]
    orig_rt = drv._real_traffic
    n_rt, n_we = [0], [0]

    def inspect_stub(*a, **k):
        return True, cell["n"], drv.T_VERIFY, ""

    def rt(*a, **k):
        n_rt[0] += 1
        return orig_rt(*a, **k)

    cls_we = drv.Qwen38SegmentDriver._whole_eligible

    def we(runner, n_req, rows):
        n_we[0] += 1
        return cls_we(d, runner, n_req, rows)

    d._whole_eligible = we
    base_drv.MegakernelDriver._inspect_step_detail = staticmethod(inspect_stub)
    drv._real_traffic = rt
    trace = []
    try:
        runner = NS(
            input_batch=NS(num_computed_tokens_cpu=np.zeros(128, dtype=np.int32)),
            warmup_done=False,
            vllm_config=NS(label="runner_cfg"),
        )
        for step in range(steps):
            if l6_steps:
                _l6_begin()
            n = rng.randint(1, 26)
            cell["n"] = n
            need = n * drv.T_VERIFY
            r = rng.random()
            if r < 0.08:
                rows = rng.choice((20, 40, 100))  # not a bucket
            else:
                rows = next((b for b in BUCKETS if b >= need), 128)
            ctx = np.array([rng.randint(1, 3000) for _ in range(n)], dtype=np.int32)
            if rng.random() < 0.12:
                ctx[rng.randrange(n)] = rng.randint(
                    4090, 5000
                )  # past the whole-step cap
            if rng.random() < 0.1:
                ctx[:] = rng.randint(1, 64)  # warm-up-like traffic (not real)
            runner.input_batch.num_computed_tokens_cpu[:] = 0
            runner.input_batch.num_computed_tokens_cpu[:n] = ctx
            runner.warmup_done = step >= 6
            ids = torch.arange(rows, dtype=torch.int32) + step
            pos = torch.arange(rows, dtype=torch.int32) * 3
            kw = (
                {"context_lens": torch.tensor(ctx, dtype=torch.int32)}
                if rng.random() < 0.5
                else None
            )
            ok, out = d.try_forward(runner, ids, pos, None, None, kw)
            trace.append(
                (step, n, rows, bool(ok), None if out is None else out.tolist())
            )
    finally:
        base_drv.MegakernelDriver._inspect_step_detail = orig_inspect
        drv._real_traffic = orig_rt
    if counts is not None:
        counts["real_traffic"] = n_rt[0]
        counts["whole_eligible"] = n_we[0]
    state = (
        sorted(d.stats.items()),
        sorted(d.counters.items()),
        d.whole_calls,
        d.mk_calls,
        d.seq,
        d.check_left,
        d.wholecheck_left,
        sorted(d.check_warm),
        sorted(d.wholecheck_warm),
    )
    return trace, rec, state


# --------------------------------------------------------------------------------------
class RunnerLog:
    """Records each fast-runner call: which caller objects it received (by identity)."""

    def __init__(self):
        self.calls: list = []


def _make_exe(sub: torch.fx.GraphModule, log: RunnerLog, name: str, as_list: bool):
    from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
        TorchTpuCompiledExecutable,
    )

    exe = TorchTpuCompiledExecutable.__new__(TorchTpuCompiledExecutable)

    def fast_runner(args):
        log.calls.append((name, args))
        out = sub(*args)
        out = list(out) if isinstance(out, (tuple, list)) else [out]
        return out if as_list else tuple(out)

    exe.__dict__["_fast_runner"] = fast_runner
    exe.__dict__["_executable"] = None
    return exe


def build_split_exe(
    fn: Any, log: RunnerLog, name: str, partitions: int = 1, as_list: bool = False
):
    """A torch_tpu _SplitCompiledExecutable over split_module(fn) (one or more TPU
    partitions),
    stitched as torch_tpu's _SubmodCompiler does (compiled_<submod> =
    _WrapperModule(exe, unwrap))."""
    from torch.fx.passes.split_module import split_module
    from torch_tpu._internal.compile import split_compiler as sc

    gm = torch.fx.symbolic_trace(fn)
    ops = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    cut = {
        n: (0 if i < max(1, len(ops) // partitions) else 1) for i, n in enumerate(ops)
    }
    split = split_module(gm, None, lambda n: cut.get(n, 0) if partitions > 1 else 0)
    if hasattr(sc, "_call_partitions_in_order"):
        sc._call_partitions_in_order(split)
    for n in list(split.graph.nodes):
        if n.op == "call_module":
            sub = split.get_submodule(str(n.target))
            single = not any(
                u.target is __import__("operator").getitem for u in n.users
            )
            exe = _make_exe(sub, log, f"{name}:{n.target}", as_list)
            split.delete_submodule(str(n.target))
            n.target = "compiled_" + str(n.target)
            split.add_submodule(str(n.target), sc._WrapperModule(exe, single))
    split.recompile()
    return sc._SplitCompiledExecutable(split)


def thin_graphs():
    """(name, fn, input shapes, partitions, runner returns a list) — served-shaped small
    graphs."""

    def g_two_out(a, b, c):  # arguments used out of order
        return c * b + a, a - c

    def g_single(x, w):
        return (x @ w).relu()

    def g_passthrough(x, w):  # an input returned as is, next to a computed value
        return x, x + w

    def g_unused(a, b, c, d):  # b unused: the partition takes a subset
        return a * d, c + d, d - a

    def g_two_part(a, b):  # two partitions: stays on torch_tpu's path
        y = a + b
        z = y * 2
        return z - a, y

    return [
        ("two_out", g_two_out, [(8, 16), (8, 16), (8, 16)], 1, False),
        ("single", g_single, [(16, 32), (32, 8)], 1, True),
        ("passthrough", g_passthrough, [(4, 8), (4, 8)], 1, False),
        ("unused", g_unused, [(6,), (6,), (6,), (6,)], 1, True),
        ("two_part", g_two_part, [(5, 5), (5, 5)], 2, False),
    ]


def mkthin_stream(seed: int, calls: int = 300, l6_steps: bool = True):
    """Random calls on the thin_graphs executables. Returns (trace, runner-arg identity
    pattern)."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    log = RunnerLog()
    exes = [
        (name, build_split_exe(fn, log, name, parts, as_list), shapes)
        for name, fn, shapes, parts, as_list in thin_graphs()
    ]
    trace, pattern = [], []
    for i in range(calls):
        if l6_steps and i % 3 == 0:
            _l6_begin()
        name, exe, shapes = exes[rng.randrange(len(exes))]
        args = [torch.randn(s, generator=gen) for s in shapes]
        boxed = rng.random() < 0.7
        n0 = len(log.calls)
        out = exe(list(args)) if boxed else exe(*args)
        got = log.calls[n0:]
        ids = {id(a): k for k, a in enumerate(args)}
        pattern.append(
            (
                name,
                [
                    (c[0], [ids.get(id(x), "?") for x in c[1]], type(c[1]).__name__)
                    for c in got
                ],
            )
        )
        # Outputs: structure types and values; an input returned as is must be that same
        # object.
        if isinstance(out, tuple):
            o = [("in", ids[id(t)]) if id(t) in ids else ("t", t.tolist()) for t in out]
            trace.append((i, name, "tuple", o))
        else:
            trace.append(
                (
                    i,
                    name,
                    type(out).__name__,
                    ("in", ids[id(out)]) if id(out) in ids else out.tolist(),
                )
            )
    return trace, pattern


COUNTS: dict = {}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    def wipe():
        for k in list(os.environ):
            if k.startswith("VLLM_TPU_L6_") or k in (
                "VLLM_TPU_HOST_AB_PERIOD_MS",
                "VLLM_TPU_SERVED_AB",
            ):
                monkeypatch.delenv(k, raising=False)
        l6_ab._resolve()
        l6_mk._reset_for_tests()
        COUNTS.clear()

    wipe()
    orig_log = l6_ab._log_window

    def log_window():  # keep every window's counts for the assertions
        for k, v in l6_ab._state["counts"].items():
            COUNTS[k] = COUNTS.get(k, 0) + v
        orig_log()

    monkeypatch.setattr(l6_ab, "_log_window", log_window)
    yield monkeypatch
    wipe()
    with contextlib.suppress(ImportError):
        l6_mk.uninstall_mkthin_for_tests()


def _set(mp, **env):
    for k, v in env.items():
        mp.setenv(k, v)
    l6_ab._resolve()
    l6_mk._reset_for_tests()


def counts() -> dict:
    out = dict(COUNTS)
    for k, v in l6_ab._state["counts"].items():
        out[k] = out.get(k, 0) + v
    return out


# --------------------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3]


@pytest.mark.parametrize("seed", SEEDS)
def test_mkctx_matches_stock_over_random_streams(clean, seed):
    c_off, c_on = {}, {}
    off = mkctx_stream(seed, counts=c_off)
    _set(clean, VLLM_TPU_L6_MK_CTX="1")
    on = mkctx_stream(seed, counts=c_on)
    assert on[0] == off[0], "outputs / routes differ"
    assert on[1] == off[1], "program calls (tag, config, inputs) or shadow calls differ"
    assert on[2] == off[2], "driver stats / counters / budgets differ"
    whole = off[2][2]
    assert whole > 50, whole
    got = counts()
    # Engagement: every whole-step call took the lever's path; fewer numpy reads than
    # stock.
    assert got.get("mkctx.whole", 0) == whole, (got, whole)
    assert c_on["whole_eligible"] < c_off["whole_eligible"], (c_on, c_off)
    assert c_on["real_traffic"] < c_off["real_traffic"], (c_on, c_off)
    print(
        f"ENGAGEMENT mkctx seed={seed} whole={whole} "
        f"whole_eligible {c_off['whole_eligible']}->{c_on['whole_eligible']} "
        f"real_traffic {c_off['real_traffic']}->{c_on['real_traffic']}"
    )


def test_mkctx_whole_calls_run_under_the_stock_tag_and_config(clean):
    _set(clean, VLLM_TPU_L6_MK_CTX="1")
    _, rec, _ = mkctx_stream(5, steps=200)
    whole = [r for r in rec if r[0] == "whole"]
    seg = [
        r for r in rec if r[0] == "seg"
    ]  # the segment program runs only off the whole-step route
    assert whole
    assert {(r[1], r[2]) for r in whole} == {("model_mk_whole", "whole_cfg")}
    assert {(r[1], r[2]) for r in seg} <= {("model_mk_segments", "seg_cfg")}


def test_mkctx_ab_windows_match_stock(clean):
    off = mkctx_stream(7)
    _set(
        clean,
        VLLM_TPU_L6_MK_CTX="ab:1",
        VLLM_TPU_L6_AB_STEPS="7",
        VLLM_TPU_L6_AB_CONFIRM="2",
    )
    on = mkctx_stream(7)
    assert on == off
    n = counts().get("mkctx.whole", 0)
    assert 0 < n < off[2][2], (n, off[2][2])


def test_mkctx_noaot_falls_back_to_the_stock_contexts(clean):
    off = mkctx_stream(3, noaot=True)
    _set(clean, VLLM_TPU_L6_MK_CTX="1")
    on = mkctx_stream(3, noaot=True)
    assert on == off


def test_mkctx_lever_off_never_builds_the_cache(clean, monkeypatch):
    drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver"
    )

    built = []
    orig = l6_mk.whole_contexts
    monkeypatch.setattr(l6_mk, "whole_contexts", lambda *a: built.append(1) or orig(*a))
    mkctx_stream(2, steps=120)
    assert built == []
    _set(clean, VLLM_TPU_L6_MK_CTX="1")
    mkctx_stream(2, steps=120)
    assert built, "the lever never entered the cached contexts"
    assert drv is not None


def test_mkctx_check_mode_finds_no_mismatch(clean):
    off = mkctx_stream(4)
    _set(clean, VLLM_TPU_L6_MK_CTX="1", VLLM_TPU_L6_MK_CTX_CHECK="1")
    on = mkctx_stream(4)
    assert on == off
    got = counts()
    assert (
        got.get("mkctx.check_ok", 0) == off[2][2] and got.get("mkctx.mismatch", 0) == 0
    ), got


def test_mkctx_check_catches_a_broken_eligibility_memo(clean):
    """An eligibility that changes between its sites (what the memo assumes cannot
    happen) is caught
    by the CHECK on the first whole-step call; the lever then stays off for the
    process."""
    from types import SimpleNamespace as NS

    import numpy as np

    base_drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.driver"
    )
    drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver"
    )

    _set(clean, VLLM_TPU_L6_MK_CTX="1", VLLM_TPU_L6_MK_CTX_CHECK="1")
    rec = []
    d = make_driver(drv, rec)
    flip = [0]

    def we(runner, n_req, rows):
        flip[0] += 1
        return flip[0] % 2 == 1  # True, False, True, ...

    d._whole_eligible = we
    clean.setattr(
        base_drv.MegakernelDriver,
        "_inspect_step_detail",
        staticmethod(lambda *a: (True, 4, drv.T_VERIFY, "")),
    )
    runner = NS(
        input_batch=NS(num_computed_tokens_cpu=np.full(8, 100, np.int32)),
        warmup_done=True,
        vllm_config=NS(label="runner_cfg"),
    )
    for _ in range(3):
        l6_ab.begin_step()
        d.try_forward(
            runner,
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            None,
            None,
        )
    assert d.__dict__.get("_l6_mkctx_off") is True
    assert counts().get("mkctx.mismatch", 0) == 1


def test_mkctx_off_keeps_the_stock_eligibility_reads(clean, monkeypatch):
    """Lever off: _whole_eligible is read at each site as before (an eligibility that
    changes between
    the sites routes exactly as stock does)."""
    from types import SimpleNamespace as NS

    import numpy as np

    base_drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.driver"
    )
    drv = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver"
    )

    rec = []
    d = make_driver(drv, rec)
    flip = [0]

    def we(runner, n_req, rows):
        flip[0] += 1
        return flip[0] % 2 == 1

    d._whole_eligible = we
    monkeypatch.setattr(
        base_drv.MegakernelDriver,
        "_inspect_step_detail",
        staticmethod(lambda *a: (True, 4, drv.T_VERIFY, "")),
    )
    runner = NS(
        input_batch=NS(num_computed_tokens_cpu=np.full(8, 100, np.int32)),
        warmup_done=True,
        vllm_config=NS(label="runner_cfg"),
    )
    d.try_forward(
        runner,
        torch.zeros(16, dtype=torch.int32),
        torch.zeros(16, dtype=torch.int32),
        None,
        None,
    )
    assert flip[0] == 2 and rec[-1][0] == "seg", (flip, rec[-1])


def test_mkctx_check_steps_bound_the_check(clean):
    _set(
        clean,
        VLLM_TPU_L6_MK_CTX="1",
        VLLM_TPU_L6_MK_CTX_CHECK="1",
        VLLM_TPU_L6_CHECK_STEPS="50",
    )
    mkctx_stream(4, steps=300)
    got = counts()
    assert 0 < got.get("mkctx.check_ok", 0) <= 50, got


# --------------------------------------------------------------------------------------
def _thin_on(mp, **extra):
    _set(mp, **{"VLLM_TPU_L6_MK_THIN_TT": "1", **extra})
    assert l6_mk.install_mkthin(), "mkthin did not install (torch_tpu sources differ?)"


def test_mkthin_verified_sources_are_the_pod_torch_tpu():
    """The thin path mirrors these torch_tpu bodies; the pod runs the served image's
    torch_tpu."""
    got = l6_mk._source_hashes()
    print(f"MKTHIN_SOURCES {got}")
    assert got == l6_mk.THIN_SOURCES


@pytest.mark.parametrize("seed", SEEDS)
def test_mkthin_matches_stock_over_random_streams(clean, seed):
    off = mkthin_stream(seed)
    _thin_on(clean)
    on = mkthin_stream(seed)
    assert on[0] == off[0], "outputs differ"
    assert on[1] == off[1], "fast-runner arguments differ"
    got = counts()
    n_two = sum(1 for t in off[0] if t[1] == "two_part")
    assert got.get("mkthin.thin", 0) == len(off[0]) - n_two, (got, n_two)
    assert (
        got.get("mkthin.stock", 0) == n_two and got.get("mkthin.plan_refused", 0) == 1
    ), got
    print(
        f"ENGAGEMENT mkthin seed={seed} calls={len(off[0])} "
        f"thin={got.get('mkthin.thin', 0)} stock={got.get('mkthin.stock', 0)} "
        f"refused={got.get('mkthin.plan_refused', 0)}"
    )


def test_mkthin_plans(clean):
    log = RunnerLog()
    plans = {}
    for name, fn, shapes, parts, as_list in thin_graphs():
        exe = build_split_exe(fn, log, name, parts, as_list)
        plans[name] = l6_mk.thin_plan(exe)
    assert isinstance(plans["two_part"], str) and "partitions" in plans["two_part"], (
        plans["two_part"]
    )
    for name in ("two_out", "single", "passthrough", "unused"):
        assert not isinstance(plans[name], str), (name, plans[name])
    assert plans["single"].single and plans["single"].unwrap
    assert ("a", 0) in plans["passthrough"].outs
    assert len(plans["unused"].arg_idx) == 3 and plans["unused"].nph == 4


def test_mkthin_ab_windows_match_stock(clean):
    off = mkthin_stream(9)
    _thin_on(
        clean,
        VLLM_TPU_L6_MK_THIN_TT="ab:0",
        VLLM_TPU_L6_AB_STEPS="5",
        VLLM_TPU_L6_AB_CONFIRM="2",
    )
    on = mkthin_stream(9)
    assert on == off
    got = counts()
    eligible = sum(1 for t in off[0] if t[1] != "two_part")
    assert 0 < got.get("mkthin.thin", 0) < eligible, (got, eligible)


def test_mkthin_module_hooks_take_the_stock_path(clean):
    _thin_on(clean)
    log = RunnerLog()
    name, fn, shapes, parts, as_list = thin_graphs()[0]
    exe = build_split_exe(fn, log, name, parts, as_list)
    fired = []
    h = exe._split_gm.register_forward_hook(lambda m, a, o: fired.append(1))
    try:
        for _ in range(4):
            l6_ab.begin_step()
            exe([torch.randn(s) for s in shapes])
    finally:
        h.remove()
    assert len(fired) == 4
    assert counts().get("mkthin.thin", 0) == 0


def test_mkthin_refuses_recompile_fn_and_kwargs(clean):
    log = RunnerLog()
    name, fn, shapes, parts, as_list = thin_graphs()[0]
    exe = build_split_exe(fn, log, name, parts, as_list)
    exe.recompile_fn = lambda: exe
    assert "recompile_fn" in l6_mk.thin_plan(exe)


def test_mkthin_check_mode_finds_no_mismatch(clean):
    off = mkthin_stream(11)
    _thin_on(clean, VLLM_TPU_L6_MK_THIN_TT_CHECK="1")
    on = mkthin_stream(11)
    assert on == off
    got = counts()
    n_two = sum(1 for t in off[0] if t[1] == "two_part")
    assert (
        got.get("mkthin.check_ok", 0) == len(off[0]) - n_two
        and got.get("mkthin.mismatch", 0) == 0
    ), got


def test_mkthin_check_catches_a_broken_plan(clean):
    """A plan whose output mapping is wrong is caught by the CHECK (which returns
    torch_tpu's own
    result), and the executable keeps torch_tpu's path from then on."""
    _thin_on(clean, VLLM_TPU_L6_MK_THIN_TT_CHECK="1")
    log = RunnerLog()
    name, fn, shapes, parts, as_list = thin_graphs()[0]
    exe = build_split_exe(fn, log, name, parts, as_list)
    l6_ab.begin_step()
    args = [torch.randn(s) for s in shapes]
    good = exe(list(args))
    plan = exe.__dict__[l6_mk._PLAN_ATTR]
    plan.outs = tuple(reversed(plan.outs))
    l6_ab.begin_step()
    out = exe(list(args))
    assert all(torch.equal(a, b) for a, b in zip(out, good))
    assert plan.off and counts().get("mkthin.mismatch", 0) == 1
    l6_ab.begin_step()
    out = exe(list(args))
    assert all(torch.equal(a, b) for a, b in zip(out, good))


def test_mkthin_check_catches_wrong_arguments(clean):
    """A plan whose argument order is wrong is caught by the CHECK before any thin
    call."""
    _thin_on(clean, VLLM_TPU_L6_MK_THIN_TT_CHECK="1")
    log = RunnerLog()
    name, fn, shapes, parts, as_list = thin_graphs()[0]
    exe = build_split_exe(fn, log, name, parts, as_list)
    plan = l6_mk.thin_plan(exe)
    assert not isinstance(plan, str)
    plan.arg_idx = tuple(reversed(plan.arg_idx))
    plan.identity = False
    exe.__dict__[l6_mk._PLAN_ATTR] = plan
    args = [torch.randn(s) for s in shapes]
    l6_ab.begin_step()
    exe(list(args))
    assert plan.off and counts().get("mkthin.mismatch", 0) == 1


def test_mkthin_refuses_unverified_sources(clean, monkeypatch):
    _set(clean, VLLM_TPU_L6_MK_THIN_TT="1")
    from torch_tpu._internal.compile import split_compiler as sc

    before = sc._SplitCompiledExecutable.__dict__["__call__"]
    monkeypatch.setitem(
        l6_mk.THIN_SOURCES, "_WrapperModule.forward", "0000000000000000"
    )
    assert l6_mk.install_mkthin() is False
    assert sc._SplitCompiledExecutable.__dict__["__call__"] is before


def test_mkthin_off_leaves_torch_tpu_unpatched(clean):
    from torch_tpu._internal.compile import split_compiler as sc

    l6_mk.install_worker_patches()  # flag unset: no-op
    assert not getattr(
        sc._SplitCompiledExecutable.__dict__["__call__"], "_l6_thin", False
    )


def test_mkthin_composes_over_split_direct_call(clean):
    """VLLM_TPU_SPLIT_DIRECT_CALL patches _SplitCompiledExecutable.__call__ at
    worker_init; MK-THIN-TT must unwrap _tpu_direct to verify torch_tpu's
    original source and install cleanly on top of it."""
    from torch_tpu._internal.compile import split_compiler as sc

    split_direct_call = pytest.importorskip(
        "vllm_torchtpu.compilation.split_direct_call"
    )

    off = mkthin_stream(7)
    split_cls = sc._SplitCompiledExecutable
    wrapper_cls = sc._WrapperModule
    orig_split_call = split_cls.__dict__["__call__"]
    had_wrapper_call = "__call__" in vars(wrapper_cls)
    orig_wrapper_call = wrapper_cls.__dict__.get("__call__")
    try:
        split_direct_call.install(split_cls, wrapper_cls)
        assert getattr(split_cls.__dict__["__call__"], "_tpu_direct", False)
        _set(clean, VLLM_TPU_L6_MK_THIN_TT="1", VLLM_TPU_L6_MK_THIN_TT_CHECK="2")
        assert l6_mk.install_mkthin() is True
        on = mkthin_stream(7)
        assert on == off
        got = counts()
        assert got.get("mkthin.thin", 0) > 0
        assert got.get("mkthin.check_ok", 0) > 0
        assert got.get("mkthin.mismatch", 0) == 0
    finally:
        l6_mk.uninstall_mkthin_for_tests()
        split_cls.__call__ = orig_split_call
        if had_wrapper_call:
            wrapper_cls.__call__ = orig_wrapper_call
        elif "__call__" in vars(wrapper_cls):
            del wrapper_cls.__call__


def test_mkthin_materializes_lazy_split_graph_module(clean):
    """split_module under torch.compile builds a _LazyGraphModule whose
    _wrapped_call is not installed until real_recompile(); thin_plan must
    materialize it instead of permanently refusing the executable."""
    from torch.fx._lazy_graph_module import _use_lazy_graph_module

    def fn(a, b):
        return a + b, a - b

    log = RunnerLog()
    with _use_lazy_graph_module(True):
        exe = build_split_exe(fn, log, "lazy")
    gm = exe._split_gm
    assert gm._needs_recompile()
    assert type(gm).__dict__.get("_wrapped_call") is None

    _thin_on(clean, VLLM_TPU_L6_MK_THIN_TT_CHECK="2")
    a = torch.arange(4, dtype=torch.float32)
    b = torch.arange(4, dtype=torch.float32) * 2
    for _ in range(4):
        l6_ab.begin_step()
        out = exe(a, b)
        assert torch.equal(out[0], a + b) and torch.equal(out[1], a - b)

    plan = exe.__dict__[l6_mk._PLAN_ATTR]
    assert isinstance(plan, l6_mk._ThinPlan), plan
    got = counts()
    assert got.get("mkthin.plan_refused", 0) == 0, got
    assert got.get("mkthin.stock", 0) == 0, got
    assert got.get("mkthin.thin", 0) > 0, got
    assert got.get("mkthin.check_ok", 0) > 0, got
    assert got.get("mkthin.mismatch", 0) == 0, got

    # Instance-level forward override on a lazy GraphModule is still refused.
    with _use_lazy_graph_module(True):
        overridden = build_split_exe(fn, log, "lazy_overridden")
    overridden._split_gm.__dict__["forward"] = lambda *xs: xs
    assert l6_mk.thin_plan(overridden) == "split module call or forward overridden"


# ---------------------------------------------------------------------------------- reg
def test_levers_registered_and_compile_ignored():
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    want = {
        "mkctx": "VLLM_TPU_L6_MK_CTX",
        "mkthin": "VLLM_TPU_L6_MK_THIN_TT",
    }
    for lever, env in want.items():
        assert l6_ab.LEVERS[lever] == env
        assert env in envs.environment_variables and env in _TPU_COMPILE_ENV_IGNORED
    for env in ("VLLM_TPU_L6_MK_CTX_CHECK", "VLLM_TPU_L6_MK_THIN_TT_CHECK"):
        assert env in envs.environment_variables and env in _TPU_COMPILE_ENV_IGNORED


def test_import_resolves_to_the_tree_under_test():
    """Guard against a staging that silently imports the pod's installed package."""
    import vllm_torchtpu

    want = os.environ.get("Q38_L6_EXPECT_TREE")
    if not want:
        pytest.skip("Q38_L6_EXPECT_TREE not set (the CPU harness sets it)")
    got = os.path.realpath(vllm_torchtpu.__file__)
    assert got.startswith(os.path.realpath(want) + os.sep), (got, want)
