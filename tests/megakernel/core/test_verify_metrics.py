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
"""Direct unit tests for `vllm_torchtpu.megakernel.core.verify_metrics`."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.core.spec import StateDecl
from vllm_torchtpu.megakernel.core.verify_metrics import (
    DEFAULT_TOLERANCES,
    CheckResult,
    ToleranceSpec,
    VerificationReport,
    _allclose,
    _check_finite,
    _compare_state_dict,
    _safe_run,
    _spec_state_decls,
    _stat_result,
    err_metrics,
)


def test_tolerance_spec_defaults_frozen_and_overrides():
    """`ToleranceSpec` exposes frozen defaults and supports field overrides."""
    assert ToleranceSpec() == DEFAULT_TOLERANCES
    assert DEFAULT_TOLERANCES.hidden_atol == 4e-2
    assert DEFAULT_TOLERANCES.hidden_rtol == 2e-2
    assert DEFAULT_TOLERANCES.hidden_min_cos == 0.9999
    assert DEFAULT_TOLERANCES.kv_atol == 3.5e-2
    assert DEFAULT_TOLERANCES.kv_rtol == 1.5e-2
    assert DEFAULT_TOLERANCES.paged_kv_atol == 2.5e-1
    assert DEFAULT_TOLERANCES.paged_kv_rtol == 1.5e-1
    assert DEFAULT_TOLERANCES.conv_atol == 1e-2
    assert DEFAULT_TOLERANCES.conv_rtol == 1e-2
    assert DEFAULT_TOLERANCES.rec_atol == 5e-2
    assert DEFAULT_TOLERANCES.rec_rtol == 2e-2
    assert DEFAULT_TOLERANCES.approx_hidden_min_cos == 0.9999
    assert DEFAULT_TOLERANCES.approx_paged_kv_atol == 2.5e-1
    assert DEFAULT_TOLERANCES.hf_hidden_atol == 4e-2
    assert DEFAULT_TOLERANCES.hf_hidden_rtol == 2e-2
    assert DEFAULT_TOLERANCES.hf_hidden_min_cos == 0.9999

    for f in dataclasses.fields(ToleranceSpec):
        val = getattr(DEFAULT_TOLERANCES, f.name)
        assert isinstance(val, float) and val > 0.0
        if f.name.endswith("_min_cos"):
            assert 0.0 < val < 1.0

    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_TOLERANCES.kv_atol = 1.0  # type: ignore[misc]

    custom = dataclasses.replace(DEFAULT_TOLERANCES, kv_atol=1e-3, approx_rec_atol=0.25)
    assert custom.kv_atol == 1e-3
    assert custom.approx_rec_atol == 0.25
    assert custom.conv_atol == DEFAULT_TOLERANCES.conv_atol
    assert DEFAULT_TOLERANCES.kv_atol == 3.5e-2

    # Per-key override declarations validate `role` and `compare`.
    with pytest.raises(ValueError, match="invalid role"):
        StateDecl("bad_role", (2,), jnp.float32, role="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid compare"):
        StateDecl("bad_cmp", (2,), jnp.float32, compare="approx")  # type: ignore[arg-type]


def test_err_metrics_exact_within_and_beyond_tolerance():
    """`err_metrics` computes exact, ULP-scaled, zero, empty, and large errors."""
    # Empty tensors return identity metrics.
    assert err_metrics(np.zeros((0,), np.float32), np.zeros((0,), np.float32)) == (
        0.0,
        0.0,
        0,
        1.0,
    )

    # All-zero match avoids 0/0 in cosine similarity.
    z = jnp.zeros((2, 4), dtype=jnp.float32)
    assert err_metrics(z, z) == (0.0, 0.0, 0, 1.0)

    # Exact non-zero match (including bf16 inputs promoted to f32).
    ref = jnp.array([[1.0, -2.0], [0.5, 4.0]], dtype=jnp.bfloat16)
    ab, rel, ulp, cos = err_metrics(ref, ref)
    assert ab == 0.0
    assert rel == 0.0
    assert ulp == 0
    assert cos == pytest.approx(1.0, abs=1e-6)

    # Known 1-bf16-ULP error across both sub-unit (<1.0 clamped) and >=1.0 scales.
    # For scale in [1, 2): ulp_step = 2^-7 = 1/128; for [2, 4): 2^-6 = 1/64.
    ref_u = np.array([0.25, 1.0, 2.0], dtype=np.float32)
    got_u = np.array(
        [0.25 + 1.0 / 128.0, 1.0 + 1.0 / 128.0, 2.0 + 1.0 / 64.0], np.float32
    )
    ab_s, rel_s, ulp_s, cos_s = err_metrics(got_u, ref_u)
    assert ab_s == pytest.approx(1.0 / 64.0, abs=1e-7)
    assert rel_s == pytest.approx(1.0 / 128.0, abs=1e-7)
    assert ulp_s == 1
    assert cos_s > DEFAULT_TOLERANCES.hidden_min_cos
    assert _allclose(
        got_u,
        ref_u,
        atol=DEFAULT_TOLERANCES.hidden_atol,
        rtol=DEFAULT_TOLERANCES.hidden_rtol,
    )

    # Zero vs non-zero: cosine collapses to 0 and ULP is 128 for magnitude 1.0.
    ab_z, rel_z, ulp_z, cos_z = err_metrics(
        np.zeros((4,), np.float32), np.ones((4,), np.float32)
    )
    assert ab_z == pytest.approx(1.0)
    assert rel_z == pytest.approx(1.0)
    assert ulp_z == 128
    assert cos_z == pytest.approx(0.0)

    # Identical tiny-norm vectors (gn * rn << 1e-12) still report cos == 1.0.
    tiny = np.array([1e-10, -2e-10, 3e-10], dtype=np.float32)
    ab_t, rel_t, ulp_t, cos_t = err_metrics(tiny, tiny)
    assert ab_t == 0.0
    assert rel_t == 0.0
    assert ulp_t == 0
    assert cos_t == pytest.approx(1.0, abs=1e-6)

    # Large error beyond tolerance (opposite direction).
    ab_b, rel_b, ulp_b, cos_b = err_metrics(-ref_u, ref_u)
    assert ab_b == pytest.approx(4.0)
    assert rel_b == pytest.approx(2.0)
    assert ulp_b == 256
    assert cos_b == pytest.approx(-1.0, abs=1e-6)
    assert not _allclose(
        -ref_u,
        ref_u,
        atol=DEFAULT_TOLERANCES.hidden_atol,
        rtol=DEFAULT_TOLERANCES.hidden_rtol,
    )


def test_err_metrics_nan_inf_finite_and_shape_mismatch():
    """`err_metrics`, `_allclose`, and `_check_finite` handle NaN, inf, and shapes."""
    ref = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    # NaN propagates into max_abs/max_rel/cos; finite-element ULP stays 0.
    got_nan = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    ab_n, rel_n, ulp_n, cos_n = err_metrics(got_nan, ref)
    assert math.isnan(ab_n)
    assert math.isnan(rel_n)
    assert ulp_n == 0
    assert math.isnan(cos_n)
    assert not _allclose(got_nan, ref, atol=1.0, rtol=1.0)
    assert not _check_finite(got_nan)

    # Inf vs finite returns non-finite metrics cleanly without raising, computing
    # ULP over finite elements (0 when finite elements match, 1 when 1 ULP off).
    got_inf = np.array([1.0, np.inf, 3.0], dtype=np.float32)
    ab_inf, rel_inf, ulp_inf, cos_inf = err_metrics(got_inf, ref)
    assert math.isinf(ab_inf)
    assert math.isinf(rel_inf)
    assert ulp_inf == 0
    assert math.isnan(cos_inf)
    assert not _allclose(got_inf, ref, atol=1.0, rtol=1.0)
    assert not _check_finite(got_inf)

    got_inf_1ulp = np.array([1.0 + 1.0 / 128.0, np.inf, 3.0], dtype=np.float32)
    ab_i1, rel_i1, ulp_i1, cos_i1 = err_metrics(got_inf_1ulp, ref)
    assert math.isinf(ab_i1) and math.isinf(rel_i1) and ulp_i1 == 1
    assert math.isnan(cos_i1)

    # All-non-finite pair returns ulp == 0 cleanly.
    ab_all, rel_all, ulp_all, cos_all = err_metrics(
        np.array([np.inf], dtype=np.float32), np.array([1.0], dtype=np.float32)
    )
    assert math.isinf(ab_all) and math.isinf(rel_all) and ulp_all == 0
    assert math.isnan(cos_all)

    # Matching infs yield NaN diff (`inf - inf`), NaN cos, and fail `_check_finite`.
    ab_i, rel_i, ulp_i, cos_i = err_metrics(got_inf, got_inf)
    assert math.isnan(ab_i) and math.isnan(rel_i) and ulp_i == 0 and math.isnan(cos_i)
    assert not _check_finite(got_inf)

    # Non-finite against zero norm still returns NaN cosine (not 0.0).
    _, _, _, cos_zn = err_metrics(
        np.zeros((2,), dtype=np.float32), np.array([np.nan, 0.0], dtype=np.float32)
    )
    assert math.isnan(cos_zn)

    # Non-floating dtypes are always treated as finite.
    assert _check_finite(np.array([0, 7, -3], dtype=np.int32))
    assert _check_finite(ref)

    # Shape mismatch with different sizes fails both `err_metrics` and `_allclose`.
    a23 = np.ones((2, 3), dtype=np.float32)
    a24 = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        err_metrics(a23, a24)
    assert not _allclose(a23, a24, atol=1.0, rtol=1.0)

    # Shape mismatch with equal element count: `_allclose` still rejects it.
    a42 = np.ones((4, 2), dtype=np.float32)
    assert not _allclose(a24, a42, atol=1.0, rtol=1.0)


def test_compare_state_dict_missing_extra_shape_and_modes():
    """`_compare_state_dict` checks missing/extra keys, shapes, and compare modes."""
    ref_st = {
        "kc": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "conv": np.array([1.0, 2.0], dtype=np.float32),
        "rec": np.array([1.0, -1.0], dtype=np.float32),
        "tok": np.array([10, 20], dtype=np.int32),
        "cos_only": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "free_st": np.array([1.0, 2.0], dtype=np.float32),
    }
    decls = {
        "tok": StateDecl("tok", (2,), jnp.int32, role="token", compare="exact"),
        "cos_only": StateDecl("cos_only", (3,), jnp.float32, compare="cos"),
        "free_st": StateDecl("free_st", (2,), jnp.float32, compare="none"),
        "extra_ok": StateDecl("extra_ok", (2,), jnp.float32, compare="none"),
        "extra_bad": StateDecl("extra_bad", (2,), jnp.float32, compare="none"),
    }

    # Happy path: exact match, collinear cos_only (scaled 3x), wildly different finite
    # `compare="none"`, finite extra `compare="none"`, and undeclared extra key.
    got_ok = {
        "kc": ref_st["kc"] + 1e-3,
        "conv": ref_st["conv"] + 1e-3,
        "rec": ref_st["rec"] + 1e-3,
        "tok": ref_st["tok"].copy(),
        "cos_only": ref_st["cos_only"] * 3.0,
        "free_st": np.array([999.0, -999.0], dtype=np.float32),
        "extra_ok": np.array([42.0, -7.0], dtype=np.float32),
        "undeclared_extra": np.array([1.0], dtype=np.float32),
    }
    m_ok: dict[str, Any] = {}
    failed_ok: list[str] = []
    _compare_state_dict(
        got_ok,
        ref_st,
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="ok",
        m_out=m_ok,
        failed=failed_ok,
        state_decls=decls,
    )
    assert failed_ok == []
    assert m_ok["extra_ok_max_abs"] == 0.0
    assert m_ok["free_st_max_abs"] == 0.0
    assert m_ok["tok_max_abs"] == 0.0
    assert m_ok["cos_only_min_cos"] == pytest.approx(1.0, abs=1e-6)
    assert "undeclared_extra_max_abs" not in m_ok

    # Failure modes: missing key, shape mismatch (same total size), non-finite extra
    # and in-ref `compare="none"`, exact mismatch on small diff, and cos failure.
    got_bad = {
        # "kc" intentionally omitted -> missing key
        "conv": ref_st["conv"].reshape(2, 1),  # shape (2, 1) != (2,)
        "rec": ref_st["rec"].copy(),
        "tok": np.array([10, 21], dtype=np.int32),
        "cos_only": np.array([1.0, -2.0, 3.0], dtype=np.float32),
        "free_st": np.array([1.0, np.nan], dtype=np.float32),
        "extra_bad": np.array([np.inf, 0.0], dtype=np.float32),
    }
    m_bad: dict[str, Any] = {}
    failed_bad: list[str] = []
    _compare_state_dict(
        got_bad,
        ref_st,
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="bad",
        m_out=m_bad,
        failed=failed_bad,
        state_decls=decls,
    )
    assert any("bad extra_bad non-finite" in msg for msg in failed_bad)
    assert any("bad missing state key 'kc'" in msg for msg in failed_bad)
    assert any("bad conv shape (2, 1) != (2,)" in msg for msg in failed_bad)
    assert any("bad tok exact mismatch (max_diff=1.0)" in msg for msg in failed_bad)
    assert any("bad cos_only cos=" in msg for msg in failed_bad)
    assert any("bad free_st non-finite" in msg for msg in failed_bad)
    assert len(failed_bad) == 6
    assert m_bad["tok_max_abs"] == pytest.approx(1.0)
    assert m_bad["extra_bad_max_abs"] == 0.0
    assert m_bad["free_st_max_abs"] == 0.0

    # `compare="cos"` honors `StateDecl.min_cos` override over `ToleranceSpec`.
    ref_c = {"c": np.array([1.0, 0.0], dtype=np.float32)}
    got_c = {"c": np.array([1.0, 0.05], dtype=np.float32)}  # cos ~= 0.99875
    f_default: list[str] = []
    _compare_state_dict(
        got_c,
        ref_c,
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="c1",
        m_out={},
        failed=f_default,
        state_decls={"c": StateDecl("c", (2,), jnp.float32, compare="cos")},
    )
    assert len(f_default) == 1 and "0.9999" in f_default[0]

    f_override: list[str] = []
    _compare_state_dict(
        got_c,
        ref_c,
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="c2",
        m_out={},
        failed=f_override,
        state_decls={
            "c": StateDecl("c", (2,), jnp.float32, compare="cos", min_cos=0.99)
        },
    )
    assert f_override == []

    # `compare="cos"` fails on NaN or inf/inf (non-finite cos must never pass).
    for label, g_nf, r_nf in (
        (
            "cos_nan",
            np.array([1.0, np.nan], dtype=np.float32),
            np.array([1.0, 2.0], dtype=np.float32),
        ),
        (
            "cos_inf_inf",
            np.array([1.0, np.inf], dtype=np.float32),
            np.array([1.0, np.inf], dtype=np.float32),
        ),
    ):
        m_nf: dict[str, Any] = {}
        f_nf: list[str] = []
        _compare_state_dict(
            {"c": g_nf},
            {"c": r_nf},
            tol=DEFAULT_TOLERANCES,
            is_approx=False,
            tag=label,
            m_out=m_nf,
            failed=f_nf,
            state_decls={"c": StateDecl("c", (2,), jnp.float32, compare="cos")},
        )
        assert f_nf == [f"{label} c non-finite"]
        assert math.isnan(m_nf["c_min_cos"])

    # Overflow (`inf`) in an earlier key records `non-finite` without aborting,
    # so subsequent keys are still compared; matching `inf`/`inf` also fails.
    m_ovf: dict[str, Any] = {}
    f_ovf: list[str] = []
    _compare_state_dict(
        {
            "first_inf": np.array([1.0, np.inf], dtype=np.float32),
            "both_inf": np.array([1.0, np.inf], dtype=np.float32),
            "later_ok": np.array([1.0, 2.0], dtype=np.float32),
            "later_bad": np.array([1.0, 3.0], dtype=np.float32),
        },
        {
            "first_inf": np.array([1.0, 2.0], dtype=np.float32),
            "both_inf": np.array([1.0, np.inf], dtype=np.float32),
            "later_ok": np.array([1.0, 2.0], dtype=np.float32),
            "later_bad": np.array([1.0, 2.0], dtype=np.float32),
        },
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="ovf",
        m_out=m_ovf,
        failed=f_ovf,
    )
    assert "ovf first_inf non-finite" in f_ovf
    assert "ovf both_inf non-finite" in f_ovf
    assert any("ovf later_bad abs=" in msg for msg in f_ovf)
    assert len(f_ovf) == 3
    assert math.isinf(m_ovf["first_inf_max_abs"])
    assert m_ovf["later_ok_max_abs"] == 0.0
    assert m_ovf["later_bad_max_abs"] == pytest.approx(1.0)


def test_compare_state_dict_families_paged_kv_approx_and_decl_overrides():
    """Key-family routing (`conv`/`rec`/`kv`/`paged_kv`/`tap`), `is_approx`, and
    per-key `StateDecl` tolerances select the expected bounds."""
    base = np.ones((4,), dtype=np.float32)

    # 1. `conv` (atol+rtol=0.02 at ref=1) vs `kv` (0.05) vs `rec` (0.07) vs
    # `paged_kv` (0.40).
    # Diff = 0.03 -> fails `conv`, passes `kv` and `rec`.
    f_fam: list[str] = []
    _compare_state_dict(
        {"conv_0": base + 0.03, "kc": base + 0.03, "rec_0": base + 0.03},
        {"conv_0": base, "kc": base, "rec_0": base},
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="fam",
        m_out={},
        failed=f_fam,
    )
    assert len(f_fam) == 1 and "fam conv_0 abs=" in f_fam[0]

    # Diff = 0.06 -> fails `kv` (0.05), passes `rec` (0.07) and `paged_kv` (0.40).
    f_kv: list[str] = []
    _compare_state_dict(
        {"kc": base + 0.06, "rec_0": base + 0.06},
        {"kc": base, "rec_0": base},
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        paged_kv=False,
        tag="kv",
        m_out={},
        failed=f_kv,
    )
    assert len(f_kv) == 1 and "kv kc abs=" in f_kv[0]

    f_paged: list[str] = []
    _compare_state_dict(
        {"kc": base + 0.06},
        {"kc": base},
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        paged_kv=True,
        tag="paged",
        m_out={},
        failed=f_paged,
    )
    assert f_paged == []

    # 2. `is_approx=True` switches to `approx_*` fields on `ToleranceSpec`.
    tol_split = dataclasses.replace(
        DEFAULT_TOLERANCES, kv_atol=1e-4, kv_rtol=1e-4, approx_kv_atol=0.1
    )
    f_exact_t: list[str] = []
    _compare_state_dict(
        {"kc": base + 0.02},
        {"kc": base},
        tol=tol_split,
        is_approx=False,
        tag="strict",
        m_out={},
        failed=f_exact_t,
    )
    assert len(f_exact_t) == 1 and "strict kc abs=" in f_exact_t[0]

    f_approx_t: list[str] = []
    _compare_state_dict(
        {"kc": base + 0.02},
        {"kc": base},
        tol=tol_split,
        is_approx=True,
        tag="approx",
        m_out={},
        failed=f_approx_t,
    )
    assert f_approx_t == []

    # 3. `role="tap"` / `role="residual"` use `hidden` tolerances and enforce
    # `hidden_min_cos` even when `_allclose` passes.
    ref_tap = np.array([0.05, 0.0], dtype=np.float32)
    got_tap = np.array([0.05, 0.01], dtype=np.float32)  # abs=0.01 <= 0.04, cos~=0.9806
    for role in ("tap", "residual"):
        f_role: list[str] = []
        _compare_state_dict(
            {"h": got_tap},
            {"h": ref_tap},
            tol=DEFAULT_TOLERANCES,
            is_approx=False,
            tag=role,
            m_out={},
            failed=f_role,
            state_decls={"h": StateDecl("h", (2,), jnp.float32, role=role)},
        )
        assert len(f_role) == 1 and f"{role} h cos=" in f_role[0]

    # 4. Per-key `StateDecl` `atol`/`rtol`/`min_cos` override `ToleranceSpec`.
    f_tight: list[str] = []
    _compare_state_dict(
        {"kc": base + 1e-3},
        {"kc": base},
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="tight",
        m_out={},
        failed=f_tight,
        state_decls={"kc": StateDecl("kc", (4,), jnp.float32, atol=1e-4, rtol=1e-4)},
    )
    assert len(f_tight) == 1 and "tight kc abs=" in f_tight[0]

    f_loose: list[str] = []
    _compare_state_dict(
        {"kc": base + 0.1},
        {"kc": base},
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="loose",
        m_out={},
        failed=f_loose,
        state_decls={"kc": StateDecl("kc", (4,), jnp.float32, atol=0.2, rtol=0.2)},
    )
    assert f_loose == []

    # Explicit `min_cos` on a regular `"state"` key triggers cosine check too.
    f_mcos: list[str] = []
    _compare_state_dict(
        {"kc": got_tap},
        {"kc": ref_tap},
        tol=DEFAULT_TOLERANCES,
        is_approx=False,
        tag="mcos",
        m_out={},
        failed=f_mcos,
        state_decls={"kc": StateDecl("kc", (2,), jnp.float32, min_cos=0.999)},
    )
    assert len(f_mcos) == 1 and "mcos kc cos=" in f_mcos[0]


def test_spec_state_decls_collects_states_and_outputs():
    """`_spec_state_decls` flattens states and outputs across all modules."""
    s1 = StateDecl("kc", (2, 4), jnp.bfloat16, "r")
    o1 = StateDecl("knew", (2, 4), jnp.float32, "w")
    s2 = StateDecl("rec", (2, 4), jnp.bfloat16, "rw")

    class _Mod:
        def __init__(self, st: list[StateDecl], out: list[StateDecl]) -> None:
            self._st, self._out = st, out

        def states(self, g: Any, ex: Any) -> list[StateDecl]:
            return self._st

        def outputs(self, g: Any, ex: Any) -> list[StateDecl]:
            return self._out

    fake_spec = SimpleNamespace(all_modules=lambda: [_Mod([s1], [o1]), _Mod([s2], [])])
    decls = _spec_state_decls(fake_spec, g=None, ex=None)  # type: ignore[arg-type]
    assert decls == {"kc": s1, "knew": o1, "rec": s2}


def test_verification_report_aggregation_str_stat_result_and_safe_run():
    """`VerificationReport`, `CheckResult`, `_stat_result`, and `_safe_run`."""
    default_chk = CheckResult("noop", "passed")
    assert default_chk.max_abs_err == 0.0
    assert default_chk.max_rel_err == 0.0
    assert default_chk.max_ulp_diff == 0
    assert default_chk.min_cos == 1.0
    assert default_chk.tolerance == {}
    assert default_chk.reason == ""
    assert default_chk.details == {}

    stat_chk = _stat_result(
        CheckResult,
        "step_T1",
        "passed",
        (np.float32(0.0125), np.float32(0.005), np.int64(2), np.float32(0.99998)),
        {"atol": 4e-2},
        "",
        {"T": 1},
    )
    assert isinstance(stat_chk.max_abs_err, float)
    assert isinstance(stat_chk.max_ulp_diff, int)
    assert stat_chk.max_ulp_diff == 2
    assert stat_chk.details == {"T": 1}

    # Empty and non-empty all-passing reports pass with `allow_skipped=False`.
    empty_rep = VerificationReport("empty_model", geometry=None, checks=())
    assert empty_rep.passed
    empty_rep.assert_passed(allow_skipped=False)

    rep_all_pass = VerificationReport(
        "synth_m", geometry=SimpleNamespace(L=2), checks=(default_chk, stat_chk)
    )
    assert rep_all_pass.passed
    rep_all_pass.assert_passed(allow_skipped=False)

    # Passed + skipped report passes iff allow_skipped=True.
    skip_chk = CheckResult("hf_parity", "skipped", reason="no transformers")
    rep_skip = VerificationReport(
        "synth_m", geometry=SimpleNamespace(L=2), checks=(stat_chk, skip_chk)
    )
    assert rep_skip.passed
    rep_skip.assert_passed()
    with pytest.raises(
        AssertionError,
        match=r"verify_model\('synth_m'\).*hf_parity\(skipped: 'no transformers'\)",
    ):
        rep_skip.assert_passed(allow_skipped=False)

    # Failed report aggregates every non-passing check in `assert_passed` and `str`.
    fail_a = CheckResult("step_T4", "failed", max_abs_err=0.5, reason="abs > 0.04")
    fail_b = CheckResult("loader", "failed", reason="missing key")
    rep_fail = VerificationReport(
        "synth_m", geometry=SimpleNamespace(L=2), checks=(stat_chk, fail_a, fail_b)
    )
    assert not rep_fail.passed
    with pytest.raises(AssertionError) as exc_info:
        rep_fail.assert_passed()
    err_txt = str(exc_info.value)
    assert "verify_model('synth_m')" in err_txt
    assert "step_T4(failed: 'abs > 0.04')" in err_txt
    assert "loader(failed: 'missing key')" in err_txt
    assert "step_T1" not in err_txt

    summary = str(rep_fail)
    assert "VerificationReport" in summary
    assert "model_name='synth_m'" in summary
    assert "step_T4" in summary
    assert "abs > 0.04" in summary

    # `_safe_run` passes through healthy results and wraps raised exceptions.
    ok_res = _safe_run("good", lambda: CheckResult("good", "passed"))
    assert ok_res == CheckResult("good", "passed")

    def _boom() -> CheckResult:
        raise RuntimeError("boom")

    err_res = _safe_run("bad_run", _boom)
    assert err_res.name == "bad_run"
    assert err_res.status == "failed"
    assert err_res.reason == "RuntimeError: boom"
