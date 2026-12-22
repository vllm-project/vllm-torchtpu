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
"""Pure-CPU Cartesian permutation, monotonicity, optimality, and knob tests."""

from __future__ import annotations

import ast
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import pytest

import tests.megakernel.advisor_test_helpers as th
from vllm_torchtpu.megakernel.advisor import (
    chips,
    constants,
    models,
    regimes,
    roofline,
    specs,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Mapping

PRESETS = tuple(models.MODEL_PRESETS)
PRESET_COUNT = 6
FORBIDDEN_UI = frozenset({"report", "workbench", "serve", "assets"})
BAND_TOL, WT_TOL, TPUT_TOL, DROP_TOL = 0.02, 0.0001, 0.05, 1e-6
CTX_GRID = (1024, 4096, 32768, 131072, 262144)
BATCH_GRID, LAYERS_3, PP_GRID = (1, 4, 16, 64), (59, 60, 61), (1, 2, 3, 4, 8)
OVH_SWEEP = (0.0, 0.001, 0.01, 0.1, 1.0, 5.0)
ETA_SWEEP = (0.2, 0.4, 0.6, 0.8, 1.0)
CAP_SWEEP = (0.2, 0.5, 0.8, 0.92, 1.0)
VMEM_SWEEP = (8.0, 16.0, 32.0, 48.0, 62.0)
MB_K, MEAS_FAST_US, VMEM_TINY_MIB, OVH_LOCK, MB_K2 = 3, 1000.0, 2.0, 50.0, 2
MIN_COVERING_EVALUATED_CELLS = 220
BASE_DEC_8 = specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8)
_RAW_ADVISE = verdict.advise
_RAW_EVAL_SCOPES = roofline.evaluate_scopes_with_context
_ADVISE_CACHE: dict[tuple[object, ...], specs.AdvisorReport] = {}
_SCOPE_CACHE: dict[tuple[object, ...], roofline.EvaluatedScopes] = {}


def _cached_eval_scopes(
    profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    chip_spec: chips.ChipSpec,
    *,
    options: roofline.ScopeEvalOptions | None = None,
) -> roofline.EvaluatedScopes:
    """Memoize pure scope evaluation when no trace measurements override priors."""
    opts = options or roofline.ScopeEvalOptions()
    if opts.measurements is not None:
        return _RAW_EVAL_SCOPES(profile, workload, chip_spec, options=options)
    wl_key = (
        workload
        if workload.objective == "step"
        else replace(workload, objective="step")
    )
    key = (profile.name, profile, wl_key, chip_spec.name, opts.plan_error, opts.priors)
    cached = _SCOPE_CACHE.get(key)
    if cached is not None:
        return cached
    res = _RAW_EVAL_SCOPES(profile, workload, chip_spec, options=options)
    _SCOPE_CACHE[key] = res
    return res


def _cached_advise(
    profile: models.ModelProfile | str | Mapping[str, object],
    workload: specs.WorkloadSpec,
    chip: chips.ChipSpec | str = constants.DEFAULT_CHIP,
    *,
    measurements: specs.MeasurementsData
    | str
    | Path
    | Mapping[str, object]
    | None = None,
    priors: specs.CostModelPriors | None = None,
) -> specs.AdvisorReport:
    """Memoize pure `advise()` evaluations keyed by `(profile, workload, chip, ...)`."""
    if not isinstance(profile, (models.ModelProfile, str)) or not isinstance(
        measurements, (str, Path, type(None))
    ):
        return (
            _RAW_ADVISE(profile, workload, chip, measurements=measurements)
            if priors is None
            else _RAW_ADVISE(
                profile, workload, chip, measurements=measurements, priors=priors
            )
        )
    prof_name = profile if isinstance(profile, str) else profile.name
    chip_key = chip.name if isinstance(chip, chips.ChipSpec) else chip
    key = (prof_name, profile, workload, chip_key, priors, measurements)
    cached = _ADVISE_CACHE.get(key)
    if cached is not None:
        return cached
    res = (
        _RAW_ADVISE(profile, workload, chip, measurements=measurements)
        if priors is None
        else _RAW_ADVISE(
            profile, workload, chip, measurements=measurements, priors=priors
        )
    )
    _ADVISE_CACHE[key] = res
    return res


def _install_advise_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route `verdict.advise` and scope evaluation through pure caches."""
    monkeypatch.setattr(verdict, "advise", _cached_advise)
    monkeypatch.setattr(regimes, "advise", _cached_advise)
    monkeypatch.setattr(verdict, "evaluate_scopes_with_context", _cached_eval_scopes)
    monkeypatch.setattr(roofline, "evaluate_scopes_with_context", _cached_eval_scopes)


def _floor(rep: specs.AdvisorReport) -> float:
    """Extract `step_floor_us` float from an AdvisorReport."""
    return float(rep.metrics["step_floor_us"]["value"])


def _assert_zero_ui_imports() -> None:
    """Verify this permutation suite never imports any L3 UI module."""
    tree = ast.parse(Path(__file__).read_text("utf-8"), filename=str(__file__))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.rsplit(".", maxsplit=1)[-1])
            mods.update(al.name for al in node.names)
        elif isinstance(node, ast.Import):
            mods.update(al.name.rsplit(".", maxsplit=1)[-1] for al in node.names)
    assert not (mods & FORBIDDEN_UI)


def _synthetic_edge_profiles() -> tuple[models.ModelProfile, ...]:
    """Build 8 compact synthetic edge profiles for covering-matrix checks."""
    sp, hc = th.make_sparse_spec, specs.HyperConnectionSpec
    csa = replace(
        sp("csa", window_tokens=128, window_bytes_per_token=512.0),
        window_layers=tuple(range(8)),
    )
    msa = sp("msa", window_tokens=128, select_tokens=0)
    hl = hc("lowrank", num_streams=4, lowrank_dim=64, has_final_mixer=True)
    hm = hc("mhc", num_streams=4, sinkhorn_iters=4)
    k0 = {"num_layers": 8, "num_attention_layers": 0, "num_linear_layers": 8}
    k1 = {"num_kv_heads": 0, "linear_key_heads": 8, "linear_value_heads": 16}
    k2 = {"linear_key_dim": 64, "linear_value_dim": 64, "linear_conv_kernel": 4}
    m0 = {"num_layers": 59, "num_attention_layers": 59, "num_experts": 16}
    m1 = {"top_k": 2, "moe_intermediate_size": 1024, "num_moe_layers": 59}
    rows: list[tuple[str, dict[str, object]]] = [
        ("syn-dense", {"num_layers": 12, "num_attention_layers": 12}),
        ("syn-zero-kv", {**k0, **k1, **k2, "state_dtype": "fp32"}),
        ("syn-csa", {"num_layers": 8, "num_kv_heads": 4, "sparse_attn": csa}),
        ("syn-msa", {"num_layers": 8, "num_kv_heads": 4, "sparse_attn": msa}),
        ("syn-hc-final", {"num_layers": 8, "num_kv_heads": 4, "hyper_connection": hl}),
        ("syn-mhc", {"num_layers": 8, "num_kv_heads": 4, "hyper_connection": hm}),
        ("syn-59", {**m0, **m1}),
    ]
    tbl = (th.build_engram_host_table(layers=(2,)),)
    profs = [th.make_profile(s, **kw) for s, kw in rows]
    profs[3] = models.finalize_model_profile(replace(profs[3], dcp_span="tp_group"))
    ced = th.make_ced_profile(
        "syn-ced", num_layers=8, ced_boundary=4, **m1, host_tables=tbl
    )
    return (*profs, ced)


def _covering_measurements(
    mode: str, prof: models.ModelProfile, wl: specs.WorkloadSpec, chip: str
) -> specs.MeasurementsData | str | None:
    """Build deterministic measurement fixture matching calibration tier."""
    if mode in ("none", "bundled"):
        return "bundled" if mode == "bundled" and chip == "tpu7x" else None
    s0 = {"kind": "xprof_trace", "file": f"{mode}.pb", "chip": chip, "model": prof.name}
    s1 = {"phase": wl.phase, "batch": wl.batch, "ep": wl.ep, "pp": wl.pp}
    src = {**s0, **s1, "tp": specs.effective_tp(wl)}
    p4 = {"step_time_us": {"p50": 4000.0, "p90": 4100.0, "n": 4}}
    p5 = {"step_time_us": {"p50": 5000.0, "p90": 5200.0, "n": 4}}
    if mode == "per_stage_pp2" and wl.pp > 1:
        sx, mx = {"step_unit": "per_stage"}, {"per_op_step_us": 500.0}
    elif mode == "whole_step":
        sx, mx = {"scope": "whole_step"}, p5
    else:
        sx = {"scope": "per_op", "step_unit": "e2e"}
        mx = {**p4, "per_op_step_us": 4000.0}
    pl = {"schema": constants.MEASUREMENTS_SCHEMA, "source": {**src, **sx}, **mx}
    return specs.load_measurements(pl, chip_name=chip)


def _assert_report_invariants(
    rep: specs.AdvisorReport, mode: str, wl: specs.WorkloadSpec
) -> None:
    """Verify band ordering, strict JSON, HBM-OOM rules, and confidence tiers."""
    json.dumps(rep.to_dict(), allow_nan=False)
    for sc in rep.scopes:
        v = (sc.step_floor_strict_us, sc.step_bound_us, sc.step_achievable_us)
        u = (sc.step_upper_us, sc.step_achievable_upper_us)
        assert all(math.isfinite(x) for x in (*v, *u))
        assert 0.0 <= v[0] <= v[1] + BAND_TOL
        assert v[1] <= v[2] + BAND_TOL <= u[1] + 2 * BAND_TOL
        assert v[1] <= u[0] + BAND_TOL <= u[1] + 2 * BAND_TOL
        assert 0.0 <= sc.step_weight_strict_gb <= sc.step_weight_gb + WT_TOL
    rec = th.scope_by_name(rep, rep.recommended_scope)
    if not rep.hbm_fits:
        tp = rep.metrics["throughput_tok_s_per_chip"]
        f_ok = rec.feasible
        ui = specs.scope_ui_status(feasible=f_ok, verdict=rep.verdict, hbm_fits=False)
        assert (rep.verdict, ui) == ("hbm_oom", "overflow")
        assert (float(tp["value"]), list(tp["band"])) == (0.0, [0.0, 0.0])
        assert (rep.build_megakernel, rep.recommended_scope) == (False, "per_op")
    if mode in ("none", "bundled"):
        assert rep.confidence == "prior_only"
    elif mode == "per_stage_pp2" and wl.pp > 1:
        assert rep.confidence == "bounded"
    elif mode == "whole_step":
        assert rep.confidence != "validated_end_to_end"
    elif mode == "per_op_matched" and wl.pp == 1 and rep.hbm_fits:
        assert rep.confidence == "validated_end_to_end"


def _cover_wl(
    pb: models.ModelProfile,
    cell: tuple[
        str,
        str | None,
        str,
        int,
        tuple[int, int, int, int, int, int],
        int,
        tuple[tuple[str, bool], ...] | None,
    ],
) -> specs.WorkloadSpec:
    """Build one covering-matrix WorkloadSpec cleanly from a packed tuple."""
    phase, mm, exe, kv_pg, (tp, ep, pp, dp, dcp, pcp), rcap, ovr = cell
    ep_a = ep if pb.num_experts >= ep and pb.num_experts % ep == 0 else 1
    is_vm, is_pm = phase in ("verify", "mixed"), phase in ("prefill", "mixed")
    w0 = {"phase": phase, "batch": max(1, dp * (1 if phase == "prefill" else 4))}
    w1 = {"tp": min(tp, pb.num_attention_heads or tp), "ep": ep_a, "pp": pp, "dp": dp}
    w2 = {"dcp": dcp, "pcp": pcp if is_pm else 1, "kv_page_size": kv_pg}
    w3 = {"spec_tokens": 3 if is_vm else 0, "chunk_size": 256 if is_pm else 0}
    w4 = {"kv_split": dcp if phase != "prefill" else 1, "max_rows_per_call": rcap}
    w5 = {"execution": exe, "host_table_hbm_overrides": ovr, "isl": 4096}
    w6 = {"context": 4096, "moe_mode": mm or "masked_on_chip"}
    return specs.WorkloadSpec(
        **w0, **w1, **w2, **w3, **w4, **w5, **w6, moe_mode_explicit=mm is not None
    )


def test_physics_covering_matrix_invariants() -> None:
    """Verify explicit `itertools.product` cells across 6 presets and 8 synthetics."""
    _assert_zero_ui_imports()
    assert len(PRESETS) == PRESET_COUNT
    profs = (*map(models.resolve_model_profile, PRESETS), *_synthetic_edge_profiles())
    tpu7x, v6e = chips.resolve_chip_spec("tpu7x"), chips.resolve_chip_spec("v6e")
    hbm95, vm128, vm124 = 95 << 30, 128 << 20, 124 << 20
    v_k = {"name": "v5p_custom", "hbm_capacity_bytes": hbm95, "native_ocp_fp8": False}
    v5p = replace(tpu7x, **v_k, vmem_capacity_bytes=vm128, vmem_usable_bytes=vm124)
    with pytest.raises(chips.UnsupportedChipError):
        chips.resolve_chip_spec("v5p")
    chip_pool, phases, exes, row_caps = (
        (tpu7x, v6e, v5p),
        ("decode", "verify", "prefill", "mixed"),
        ("full", "ced"),
        (0, 16, 32),
    )
    moe_m = (None, "masked_on_chip", "grouped_on_chip", "grouped_in_hbm", "dense_mlp")
    kv_a = (("fp8", 64), ("bf16", 64), ("turboquant_4bit_nc", 64))
    kv_opts = (*kv_a, ("turboquant_4bit_nc", 16), ("int4_per_token_head", 64))
    meshes = (
        *((8, 8, p, 1, 1, 1) for p in (1, 2, 4, 8)),
        (4, 8, 1, 2, 1, 1),
        (1, 8, 1, 8, 1, 1),
        (8, 8, 1, 1, 4, 1),
        (8, 8, 1, 1, 1, 2),
    )
    m_modes = ("none", "bundled", "per_stage_pp2", "whole_step", "per_op_matched")
    ht_modes: tuple[bool, ...] = (False, True)
    host_profs = tuple(p for p in profs if p.host_tables)
    d_kv, d_m, d_rc, d_mm = kv_opts[0], meshes[0], row_caps[0], m_modes[0]
    grid_cases = (
        *(
            (pb, phase, None, exe, d_kv, d_m, d_rc, d_mm, tpu7x, None)
            for pb, phase, exe in itertools.product(profs, phases, exes)
        ),
        *(
            (pb, "decode", None, "full", d_kv, d_m, d_rc, d_mm, chip, None)
            for pb, chip in itertools.product(profs[:PRESET_COUNT], chip_pool)
        ),
        *(
            (profs[0], phase, mm, "full", kv_opt, d_m, d_rc, d_mm, tpu7x, None)
            for phase, mm, kv_opt in itertools.product(phases, moe_m, kv_opts)
        ),
        *(
            (profs[4], "decode", mm, exe, d_kv, d_m, d_rc, d_mm, tpu7x, None)
            for mm, exe in itertools.product(moe_m, exes)
        ),
        *(
            (profs[1], "decode", None, "full", d_kv, mesh, d_rc, mmode, tpu7x, None)
            for mesh, mmode in itertools.product(meshes, m_modes)
        ),
        *(
            (profs[0], phase, None, "full", d_kv, d_m, rcap, d_mm, tpu7x, None)
            for phase, rcap in itertools.product(phases, row_caps)
        ),
        *(
            (pb, phase, None, "full", d_kv, d_m, d_rc, d_mm, tpu7x, ht_val)
            for pb, phase, ht_val in itertools.product(host_profs, phases, ht_modes)
        ),
        *(
            (pb, "decode", None, exe, d_kv, d_m, d_rc, d_mm, tpu7x, ht_val)
            for pb, exe, ht_val in itertools.product(host_profs, exes, ht_modes)
        ),
    )
    pcache: dict[tuple[str, str], models.ModelProfile] = {}
    ran, invalid = 0, 0
    for case in grid_cases:
        pb, phase, mm, exe, (kv_dt, kv_pg), mesh, rcap, mmode, chip, ht_val = case
        pk = (pb.name, kv_dt)
        prof = pcache.setdefault(pk, models.resolve_precision(pb, {"kv_dtype": kv_dt}))
        ht = prof.host_tables
        ovr = tuple((t.name, ht_val) for t in ht) if ht and ht_val is not None else None
        wl = _cover_wl(pb, (phase, mm, exe, kv_pg, mesh, rcap, ovr))
        meas = _covering_measurements(mmode, prof, wl, chip.name)
        if vmem.collect_validation_reasons(prof, wl, chip)[1]:
            with pytest.raises(errors.MegakernelConfigError):
                verdict.advise(prof, wl, chip, measurements=meas)
            invalid += 1
            continue
        rep = verdict.advise(prof, wl, chip, measurements=meas)
        _assert_report_invariants(rep, mmode, wl)
        ran += 1
    assert ran >= MIN_COVERING_EVALUATED_CELLS
    assert invalid > 0


def _assert_preset_monotonicity(
    prof: models.ModelProfile, lay: models.ParallelLayout, tpu7x: chips.ChipSpec
) -> None:
    """Verify context 1K->256K across pp=(1,2,4) and batch 1->64 monotonicity."""
    for pp_deg in (1, 2, 4):
        prev_v: list[tuple[float, float, float]] | None = None
        prev_h = 0.0
        for ctx in CTX_GRID:
            wl = specs.WorkloadSpec(phase="decode", batch=lay.dp * 4, context=ctx)
            rep = verdict.advise(prof, wl.with_layout(replace(lay, pp=pp_deg)), tpu7x)
            cur_v = [
                (s.step_floor_strict_us, s.step_bound_us, s.step_achievable_us)
                for s in rep.scopes
            ]
            assert rep.hbm_used_gb >= prev_h
            if prev_v is not None:
                for p_t, c_t in zip(prev_v, cur_v, strict=True):
                    assert all(c >= p - BAND_TOL for p, c in zip(p_t, c_t, strict=True))
            prev_v, prev_h = cur_v, rep.hbm_used_gb
    pb = (0.0, 0.0, 0.0, 0.0)
    for b_v in BATCH_GRID:
        wlb = specs.WorkloadSpec(phase="decode", batch=b_v * lay.dp, context=4096)
        rb = verdict.advise(prof, wlb.with_layout(lay), tpu7x)
        po = th.scope_by_name(rb, "per_op")
        cb = (rb.hbm_used_gb, po.step_weight_gb, po.hbm_us, po.step_floor_strict_us)
        assert all(c >= p - BAND_TOL for c, p in zip(cb, pb, strict=True))
        pb = cb


def _assert_microbatch_target(
    prof: models.ModelProfile, w1: specs.WorkloadSpec, r_sz: int, tpu7x: chips.ChipSpec
) -> None:
    """Verify exact k*B and E2E k*B+r microbatch additivity for one workload."""
    cap, adv, sc_fn = w1.batch // w1.dp, verdict.advise, th.scope_by_name
    pp_fn = roofline.evaluate_pipeline_stage_totals
    wk = replace(w1, batch=MB_K * w1.batch, max_rows_per_call=cap)
    wr = replace(w1, batch=r_sz)
    wc = replace(w1, batch=MB_K2 * w1.batch + r_sz, max_rows_per_call=cap)
    r1, rk, rr, rc = (adv(prof, w, tpu7x) for w in (w1, wk, wr, wc))
    flds = ("step_bound_us", "step_achievable_us", "step_upper_us", "hbm_us")
    flds2 = (*flds, "step_floor_strict_us", "step_achievable_upper_us")
    flds3 = (*flds2, "compute_us", "comm_us")
    tol = (w1.pp + 1) * BAND_TOL
    for sc in ("layer_group", "whole_step"):
        s1, sk, sr, s_c = (sc_fn(x, sc) for x in (r1, rk, rr, rc))
        if s1.feasible and sk.feasible:
            assert sk.ops_per_step == MB_K * s1.ops_per_step
            for f in flds3:
                got_f, exp_f = getattr(sk, f), MB_K * getattr(s1, f)
                assert got_f == pytest.approx(exp_f, abs=MB_K * BAND_TOL)
            exp_r = MB_K2 * s1.step_bound_us + sr.step_bound_us
            assert s_c.step_bound_us == pytest.approx(exp_r, abs=2 * MB_K2 * BAND_TOL)
    if w1.pp > 1:
        wls, reps = (w1, wk, wr, wc), (r1, rk, rr, rc)
        t1, tk, tr, tc = [
            pp_fn(prof, w, tpu7x, r.scopes) for w, r in zip(wls, reps, strict=True)
        ]
        for sc in ("layer_group", "whole_step"):
            e1, ek, er, ec = (t[sc].e2e_bound_us for t in (t1, tk, tr, tc))
            assert ek == pytest.approx(MB_K * e1, abs=MB_K * tol)
            assert ec == pytest.approx(MB_K2 * e1 + er, abs=tol)
    recs = (r1.recommended_scope, rk.recommended_scope, rc.recommended_scope)
    if recs[0] in ("layer_group", "whole_step") and len(set(recs)) == 1:
        assert _floor(rk) == pytest.approx(MB_K * _floor(r1), abs=MB_K * tol)
        f_e = MB_K2 * _floor(r1) + _floor(rr)
        assert _floor(rc) == pytest.approx(f_e, abs=2 * MB_K2 * tol)


def test_monotonicity_and_microbatch_additivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify context/batch monotonicity and exact k*B / k*B+r microbatch additivity."""
    _install_advise_cache(monkeypatch)
    tpu7x = chips.resolve_chip_spec("tpu7x")
    nondiv = th.make_profile("mb-59", num_layers=59, num_attention_layers=59)
    res_p, dp = models.resolve_model_profile, models.DEPLOYMENT_PRESETS
    for slug in PRESETS:
        _assert_preset_monotonicity(res_p(slug), dp[slug].decode, tpu7x)
    sl_3 = ("qwen3.8-flash-next", "deepseek-v4.1-flash", "kimi-k3")
    q38, d41, k3 = (res_p(s) for s in sl_3)
    rows = (
        (nondiv, 8, 1, 1, 1, 4, 2, 0.0),
        (nondiv, 8, 1, 1, 1, 4, 2, OVH_LOCK),
        (nondiv, 8, 1, 1, 3, 4, 2, 0.0),
        (q38, 8, 1, 8, 4, 4, 2, OVH_LOCK),
        (d41, 1, 8, 8, 2, 16, 8, 0.0),
        (k3, 32, 1, 32, 8, 4, 2, 0.0),
    )
    for prof, tp_d, dp_d, ep_d, pp_d, b_sz, r_sz, ovh in rows:
        wl = replace(BASE_DEC_8, batch=b_sz, tp=tp_d, dp=dp_d, ep=ep_d)
        w_m = replace(wl, pp=pp_d, op_overhead_us=ovh)
        _assert_microbatch_target(prof, w_m, r_sz, tpu7x)


def test_feature_non_silent_ignore_regressions() -> None:
    """Verify shared KV MQA, LoRA, mHC, dense-prefix, and VMEM OOM regressions."""
    tpu7x, adv, sc = chips.resolve_chip_spec("tpu7x"), verdict.advise, th.scope_by_name
    mp, hc, sp = th.make_profile, specs.HyperConnectionSpec, th.make_sparse_spec
    sa_b = sp("csa", window_tokens=128, window_bytes_per_token=512.0)
    sa = replace(sa_b, window_layers=tuple(range(8)), shared_kv_mqa=False)
    p0 = mp("mqa-off", num_layers=8, hidden_size=4096, num_kv_heads=1, sparse_attn=sa)
    sa1 = replace(sa, shared_kv_mqa=True)
    p1 = mp("mqa-on", num_layers=8, hidden_size=4096, num_kv_heads=1, sparse_attn=sa1)
    wl_s = replace(BASE_DEC_8, context=4096, tp=1, ep=1)
    r0, r1 = adv(p0, wl_s, tpu7x), adv(p1, wl_s, tpu7x)
    assert sc(r1, "per_op").step_weight_gb < sc(r0, "per_op").step_weight_gb
    assert r1.hbm_used_gb < r0.hbm_used_gb
    with pytest.raises(errors.MegakernelConfigError, match="o_lora_rank"):
        mp("lora-o", kv_lora_rank=512, q_lora_rank=1536, o_lora_rank=512, o_groups=4)
    with pytest.raises(errors.MegakernelConfigError, match="has_final_mixer"):
        hc("mhc", num_streams=4, sinkhorn_iters=4, has_final_mixer=True)
    for slug in ("kimi-k3", "glm-5.2", "minimax-m3.1-flash"):
        prof = models.resolve_model_profile(slug)
        dense_n = prof.num_layers - prof.num_moe_layers
        assert dense_n > 0
        plan = roofline.build_stage_plan(prof, replace(BASE_DEC_8, pp=8), tpu7x)
        assert plan.stages[0].num_layers - plan.stages[0].moe_layers == dense_n
        assert all(st.moe_layers == st.num_layers for st in plan.stages[1:])
    wl_vm = replace(BASE_DEC_8, vmem_budget_mib=VMEM_TINY_MIB)
    rep_oom = adv("qwen3.5-397b", wl_vm, tpu7x)
    assert sc(rep_oom, "per_op").feasible is False
    assert rep_oom.verdict == "vmem_oom"


def _same_core_bruteforce_best(
    prof: models.ModelProfile,
    base_wl: specs.WorkloadSpec,
    winner_cores: int,
    tpu7x: chips.ChipSpec,
    adv_cache: dict[tuple[object, ...], specs.AdvisorReport],
) -> tuple[bool, float, float]:
    """Return best `(meets_pref, p, s)` over same-core `(tp, dcp)` pairs."""
    best_pref, best_32k, prefer_tput = None, None, base_wl.objective == "throughput"
    p_n, hi_b = prof.name, constants.RECOMMEND_HIGH_BATCH

    def _get(w: specs.WorkloadSpec) -> specs.AdvisorReport:
        """Cache pure-CPU advise evaluations shared across objective modes."""
        ho = w.host_table_hbm_overrides
        k = (p_n, w.phase, w.batch, w.tp, w.dp, w.pp, w.dcp, w.kv_split, ho)
        if k not in adv_cache:
            adv_cache[k] = verdict.advise(prof, w, tpu7x)
        return adv_cache[k]

    for tp_c in constants.TP_CANDIDATE_DEGREES:
        for bit in range(constants.MAX_DCP_POWER_BITS):
            dcp_c = 1 << bit
            if dcp_c > tp_c or tp_c * base_wl.dp * base_wl.pp != winner_cores:
                continue
            ep_c = regimes.resolve_ep(prof, tp_c, base_wl.dp, 1, None)
            kv_s = dcp_c if dcp_c > 1 and base_wl.phase != "prefill" else 1
            cand = replace(base_wl, tp=tp_c, ep=ep_c, dcp=dcp_c, kv_split=kv_s)
            if vmem.mesh_divisibility_reasons(prof, cand, tpu7x):
                continue
            rep = _get(cand)
            if not rep.hbm_fits:
                continue
            hi_wl = replace(cand, batch=hi_b, isl=32768, context=32768)
            hi_ok = _get(hi_wl).hbm_fits
            ws = th.scope_by_name(rep, "whole_step")
            lg = th.scope_by_name(rep, "layer_group")
            pref_sc = ws if ws.feasible else (lg if lg.feasible else None)
            meets = bool(hi_ok and pref_sc is not None and pref_sc.num_vmem_splits == 1)
            tput = float(rep.metrics["throughput_tok_s_per_chip"]["value"])
            flr = _floor(rep)
            key = (-tput, flr) if prefer_tput else (flr, -tput)
            if meets and (best_pref is None or key < best_pref):
                best_pref = key
            if hi_ok and (best_32k is None or key < best_32k):
                best_32k = key
    chosen = best_pref if best_pref is not None else best_32k
    assert chosen is not None
    return (best_pref is not None, chosen[0], chosen[1])


def _assert_layer_groups_and_pp(tpu7x: chips.ChipSpec) -> None:
    """Verify layer-group search invariants and PP throughput formula oracle."""
    cross_pp = vmem.layer_groups_cross_pp_stages
    cross_fb = vmem.layer_groups_cross_fusion_breaks
    for n_l in LAYERS_3:
        syn = th.make_profile(f"lg-{n_l}", num_layers=n_l, num_attention_layers=n_l)
        for pp_d in PP_GRID:
            w_p = replace(BASE_DEC_8, tp=1, ep=1, pp=pp_d)
            breaks = vmem.active_fusion_break_layers(syn, w_p)
            lg_r = verdict.search_layer_groups(syn, w_p, tpu7x)
            for c in lg_r.candidates:
                assert not cross_pp(c.layer_groups, n_l, pp_d)
                assert not cross_fb(c.layer_groups, breaks)

    fb_cases = (
        (
            models.resolve_model_profile("qwen3.8-flash-next"),
            replace(BASE_DEC_8, host_table_hbm_overrides=(("ple", False),)),
        ),
        (
            models.resolve_model_profile("deepseek-v4.1-flash"),
            replace(BASE_DEC_8, tp=1, dp=8, ep=8),
        ),
        (
            models.resolve_model_profile("deepseek-v4.1-flash"),
            specs.WorkloadSpec(
                phase="prefill", batch=8, isl=1024, tp=1, dp=8, ep=8, execution="ced"
            ),
        ),
    )
    for fb_prof, fb_base in fb_cases:
        for pp_d in (1, 2):
            w_fb = replace(fb_base, pp=pp_d)
            breaks = vmem.active_fusion_break_layers(fb_prof, w_fb)
            assert breaks
            lg_fb = verdict.search_layer_groups(fb_prof, w_fb, tpu7x)
            assert lg_fb.best is not None
            assert not cross_pp(lg_fb.best.layer_groups, fb_prof.num_layers, pp_d)
            assert not cross_fb(lg_fb.best.layer_groups, breaks)
            for c in lg_fb.candidates:
                assert not cross_pp(c.layer_groups, fb_prof.num_layers, pp_d)
                assert (not c.feasible) or (not cross_fb(c.layer_groups, breaks))

    wl_k3 = replace(BASE_DEC_8, phase="mixed", isl=4096, osl=1024, context=4096)
    wl_k3 = replace(wl_k3, chunk_size=256, pp=2)
    wl_q35 = specs.WorkloadSpec(phase="prefill", batch=1, isl=2176, tp=1, ep=1, pp=8)
    for slug, wl_lg in (("kimi-k3", wl_k3), ("qwen3.5-397b", wl_q35)):
        lg_r = verdict.search_layer_groups(slug, wl_lg, tpu7x)
        assert lg_r.best is not None
        lg_g = lg_r.best.layer_groups
        adv_lg = verdict.advise(slug, replace(wl_lg, layer_groups=lg_g), tpu7x)
        assert lg_r.beats_per_op is (adv_lg.recommended_scope == "layer_group")
    wl_m = replace(BASE_DEC_8, context=4096, dcp=4, kv_split=4)
    wl_m = replace(wl_m, per_op_step_us=MEAS_FAST_US)
    assert not verdict.search_layer_groups("qwen3.5-397b", wl_m, tpu7x).beats_per_op

    d_wl = replace(BASE_DEC_8, phase="verify", spec_tokens=3, context=4096, dp=8)
    d_wl = replace(d_wl, ep=64, pp=8)
    d_prof = models.resolve_model_profile("deepseek-v4.1-flash")
    d_rep = verdict.advise(d_prof, d_wl, tpu7x)
    pp_t = roofline.evaluate_pipeline_stage_totals(d_prof, d_wl, tpu7x, d_rep.scopes)
    slow_us = pp_t[d_rep.recommended_scope].slowest_bound_us
    num = d_rep.active_tokens * tpu7x.devices_per_chip / (d_wl.tp * d_wl.pp * d_wl.pcp)
    got_t = float(d_rep.metrics["throughput_tok_s_per_chip"]["value"])
    assert got_t == pytest.approx(num / (slow_us * 1e-6), abs=TPUT_TOL)


def test_planning_optimality_and_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify recommend_parallelism, search_layer_groups, and PP throughput oracle."""
    _install_advise_cache(monkeypatch)
    tpu7x, acache, dcp_exp = chips.resolve_chip_spec("tpu7x"), {}, 4
    t0 = (("qwen3.5-397b", ()), ("kimi-k3", ()))
    t1 = (("qwen3.8-flash-next", (("ple", False),)), ("minimax-m3.1-flash", ()))
    wl_b = replace(BASE_DEC_8, isl=32768, context=32768, tp=1, ep=1)
    o_fn = regimes.ParallelismSearchOptions
    for slug, ov in (*t0, *t1):
        prof = models.resolve_model_profile(slug)
        for phase in ("decode", "verify", "mixed"):
            st = 3 if phase in ("verify", "mixed") else 0
            cs = 256 if phase == "mixed" else 0
            for obj in ("step", "throughput"):
                bw = replace(wl_b, phase=phase, spec_tokens=st, chunk_size=cs)
                bw = replace(bw, objective=obj, host_table_hbm_overrides=ov)
                opts = o_fn(phase=phase, host_table_hbm_overrides=ov, base_workload=bw)
                rec = regimes.recommend_parallelism(prof, tpu7x, options=opts)
                kvs = rec.dcp if rec.dcp > 1 and phase != "prefill" else 1
                rwl = replace(bw, tp=rec.tp, ep=rec.ep, dp=rec.dp, pp=rec.pp)
                rep = verdict.advise(
                    prof, replace(rwl, dcp=rec.dcp, kv_split=kvs), tpu7x
                )
                tp_v, f_v = (
                    float(rep.metrics["throughput_tok_s_per_chip"]["value"]),
                    _floor(rep),
                )
                got = (-tp_v, f_v) if obj == "throughput" else (f_v, -tp_v)
                cores = rec.tp * rec.dp * rec.pp
                exp = _same_core_bruteforce_best(prof, bw, cores, tpu7x, acache)[1:]
                assert got == pytest.approx(exp, abs=BAND_TOL)

    opt4 = o_fn(
        dcp=4, phase="decode", base_workload=replace(BASE_DEC_8, tp=1, ep=1, kv_split=2)
    )
    q35 = models.resolve_model_profile("qwen3.5-397b")
    assert regimes.recommend_parallelism(q35, tpu7x, options=opt4).dcp == dcp_exp
    _assert_layer_groups_and_pp(tpu7x)


def _assert_efficiency_and_vmem_knobs(
    qwen: models.ModelProfile, tpu7x: chips.ChipSpec
) -> None:
    """Verify efficiency, HBM cap, VMEM budget, priors, and SearchPolicy knobs."""
    adv, sc = verdict.advise, th.scope_by_name
    for eta_field in ("eta_hbm", "eta_dense", "eta_moe_grouped", "eta_ici"):
        base_b, prev_a = None, float("inf")
        for eta_val in ETA_SWEEP:
            eff = specs.EfficiencySpec(**{eta_field: eta_val})
            wl = replace(BASE_DEC_8, moe_mode="grouped_on_chip", moe_mode_explicit=True)
            po = sc(adv(qwen, replace(wl, efficiency=eff), tpu7x), "per_op")
            base_b = po.step_bound_us if base_b is None else base_b
            assert po.step_bound_us == pytest.approx(base_b, abs=DROP_TOL)
            assert po.step_achievable_us <= prev_a + DROP_TOL
            prev_a = po.step_achievable_us
    prev_ovf, ref_b = True, None
    for cap in CAP_SWEEP:
        rep = adv(qwen, replace(BASE_DEC_8, hbm_utilization_cap=cap), tpu7x)
        po = sc(rep, "per_op")
        ref_b = po.step_bound_us if ref_b is None else ref_b
        assert po.step_bound_us == pytest.approx(ref_b, abs=DROP_TOL)
        if not prev_ovf:
            assert not rep.hbm_pool_overflow
        prev_ovf = rep.hbm_pool_overflow
    pt, ps, pb, pa = 0, 1 << 30, float("inf"), float("inf")
    for mb in VMEM_SWEEP:
        wl_vm = replace(BASE_DEC_8, batch=64, vmem_budget_mib=mb)
        ws = sc(adv(qwen, wl_vm, tpu7x), "whole_step")
        assert ws.max_vmem_tokens >= pt
        assert ws.num_vmem_splits <= ps
        assert ws.step_bound_us <= pb + DROP_TOL
        assert ws.step_achievable_us <= pa + DROP_TOL
        pt, ps = ws.max_vmem_tokens, ws.num_vmem_splits
        pb, pa = ws.step_bound_us, ws.step_achievable_us


def test_knob_smoothness_and_determinism() -> None:
    """Verify continuous knob smoothness across regimes/priors and determinism."""
    tpu7x = chips.resolve_chip_spec("tpu7x")
    qwen = models.resolve_model_profile("qwen3.5-397b")
    adv, sc = verdict.advise, th.scope_by_name
    for regime in get_args(specs.DispatchRegime):
        prev_v = (-1.0, -1.0, -1.0, -1.0)
        for ovh in OVH_SWEEP:
            wl_r = replace(BASE_DEC_8, dispatch_regime=regime, op_overhead_us=ovh)
            if regime == "zero_floor" and ovh > 0.0:
                with pytest.raises(errors.MegakernelConfigError, match="zero_floor"):
                    adv(qwen, wl_r, tpu7x)
                continue
            rep = adv(qwen, wl_r, tpu7x)
            po = sc(rep, "per_op")
            lg_v = float(rep.metrics["launch_gap_us"]["value"])
            bc_v = float(rep.metrics["boundary_cost_us"]["value"])
            cur_v = (po.step_bound_us, po.step_achievable_us, lg_v, bc_v)
            assert all(c >= p - DROP_TOL for c, p in zip(cur_v, prev_v, strict=True))
            prev_v = cur_v
    _assert_efficiency_and_vmem_knobs(qwen, tpu7x)
    p_k0 = ("compiled_xla_gap_p50_us", "compiled_xla_gap_p90_us")
    p_k1 = ("default_launch_gap_val_us", "default_launch_gap_upper_us")
    p_keys = (*p_k0, *p_k1, "eta_pcie")
    p_lo = specs.CostModelPriors(
        **dict(zip(p_keys, (0.5, 1.0, 0.5, 1.0, 0.5), strict=True)),
        collective_latency_us_bracket=(1.0, 2.0),
    )
    p_hi = specs.CostModelPriors(
        **dict(zip(p_keys, (2.0, 3.0, 2.0, 3.0, 0.9), strict=True)),
        collective_latency_us_bracket=(3.0, 8.0),
    )
    wl_pri = replace(BASE_DEC_8, dispatch_regime="compiled_xla")
    hi_b = sc(adv(qwen, wl_pri, tpu7x, priors=p_hi), "per_op").step_bound_us
    lo_b = sc(adv(qwen, wl_pri, tpu7x, priors=p_lo), "per_op").step_bound_us
    assert hi_b > lo_b
    pol_lo = specs.SearchPolicy(max_dcp_power_bits=1)
    pol_hi = specs.SearchPolicy(max_dcp_power_bits=4)
    q38 = models.resolve_model_profile("qwen3.8-flash-next")
    rec_lo = regimes.recommend_parallelism(
        q38, tpu7x, options=regimes.ParallelismSearchOptions(policy=pol_lo)
    )
    rec_hi = regimes.recommend_parallelism(
        q38, tpu7x, options=regimes.ParallelismSearchOptions(policy=pol_hi)
    )
    assert (rec_lo.dcp, rec_hi.dcp) == (1, 4)

    def _dump(slug: str) -> str:
        """Serialize default decode report deterministically."""
        wl = specs.WorkloadSpec(phase="decode", batch=16)
        rep_d = adv(slug, wl.with_layout(models.DEPLOYMENT_PRESETS[slug].decode), tpu7x)
        return json.dumps(rep_d.to_dict(), allow_nan=False, sort_keys=True)

    assert {s: _dump(s) for s in PRESETS} == {s: _dump(s) for s in reversed(PRESETS)}


def test_permutation_layer_groups_cross_active_fusion_breaks() -> None:
    """Verify active host-table and CED fusion breaks reject crossing partitions."""
    tpu7x = chips.resolve_chip_spec("tpu7x")
    cross_fb = vmem.layer_groups_cross_fusion_breaks
    cases = (
        (
            models.resolve_model_profile("qwen3.8-flash-next"),
            replace(BASE_DEC_8, host_table_hbm_overrides=(("ple", False),)),
            (1,),
            (24, 24),
        ),
        (
            models.resolve_model_profile("deepseek-v4.1-flash"),
            specs.WorkloadSpec(
                phase="prefill",
                batch=8,
                isl=1024,
                tp=1,
                dp=8,
                ep=8,
                pp=2,
                execution="ced",
            ),
            (1, 14, 20),
            (20, 20),
        ),
    )
    for prof, wl_fb, exp_breaks, bad_groups in cases:
        breaks = vmem.active_fusion_break_layers(prof, wl_fb)
        assert breaks == exp_breaks
        assert cross_fb(bad_groups, breaks) is True
        lg_res = verdict.search_layer_groups(prof, wl_fb, tpu7x)
        assert lg_res.best is not None
        assert not cross_fb(lg_res.best.layer_groups, breaks)
        assert any(
            cross_fb(cand.layer_groups, breaks) and not cand.feasible
            for cand in lg_res.candidates
        )
        rep_bad = verdict.advise(prof, replace(wl_fb, layer_groups=bad_groups), tpu7x)
        lg_scope = th.scope_by_name(rep_bad, "layer_group")
        assert lg_scope.feasible is False
        assert "fusion_break" in lg_scope.blockers
        assert (
            lg_scope.reason
            == "Layer groups cross active host-table or CED fusion break"
        )
