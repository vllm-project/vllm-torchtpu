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
"""Consolidated sparse attention (QSA/CSA/MSA) and CED tests."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, cast, get_args

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_HANDOFF_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    build_csa_shared_owner_profile,
    build_saturation_test_profiles,
    compute_decoder_param_count,
    make_cache_owner,
    make_ced_profile,
    make_chip,
    make_csa_profile,
    make_hbm_chip,
    make_hf_config,
    make_msa_profile,
    make_profile,
    make_qsa_profile,
    make_sparse_spec,
    make_vector_chip,
    make_workload,
    measure_kv_context_delta_gb,
    register_synthetic_config,
    scope_map,
    write_single_preset_json,
)
from tests.megakernel.advisor_test_helpers import (
    make_zero_floor_workload as _zwl,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    cli,
    constants,
    models,
    roofline,
    specs,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.advisor.regimes import (
    ParallelismSearchOptions,
    _EvalTarget,
    _select_layouts_for_target,
)
from vllm_torchtpu.megakernel.advisor.roofline import (
    _build_scope_context,
    _owner_stored_tokens_per_record,
    _ScopeContextBuilder,
    _sparse_indexer_proj_params,
    _StageEvalTarget,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

US_TOL2 = 2.0 * ROUND_HALF_UNIT_US
WT_TOL2 = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
HANDOFF_TOL2 = 2.0 * ROUND_HALF_UNIT_HANDOFF_MB
BYTES_PER_MB = 1_000_000.0
ZERO_LAT_CHIP_KW: dict[str, object] = {
    "collective_latency_s": 0.0,
    "collective_latency_us_bracket": (0.0, 0.0),
}


def _patch_proxy_map(
    monkeypatch: pytest.MonkeyPatch,
    mod: object,
    attr: str,
    updates: dict[str, object],
) -> None:
    """Replace an immutable MappingProxyType attribute with merged updates."""
    cur = cast("dict[str, object]", getattr(mod, attr))
    monkeypatch.setattr(mod, attr, MappingProxyType({**cur, **updates}))


def _unit_preset(monkeypatch: pytest.MonkeyPatch, name: str) -> models.DeploymentPreset:
    """Register unit tp=1/ep=1 deployment preset on `models.DEPLOYMENT_PRESETS`."""
    unit = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    _patch_proxy_map(monkeypatch, models, "DEPLOYMENT_PRESETS", {name: unit})
    return unit


def _ceil_align_cacheline(num_bytes: float) -> float:
    """Align `num_bytes` upward to an HBM cacheline boundary."""
    line = constants.HBM_CACHELINE_BYTES
    return math.ceil(num_bytes / line) * line


def _build_implicit_ced_profile(*, kind: str = "csa") -> models.ModelProfile:
    """Build a 16-layer CED profile with explicit owners having users == ()."""
    nl, ced_b = 16, 8
    kv_o = (
        make_cache_owner(0, record_tokens=2.0, record_elems=512, elem_bytes=1.0),
        make_cache_owner(8, record_tokens=1.0, record_elems=512, elem_bytes=1.0),
    )
    idx_o = (
        make_cache_owner(0, record_tokens=2.0, record_elems=128, elem_bytes=1.0),
        make_cache_owner(8, record_tokens=1.0, record_elems=128, elem_bytes=1.0),
    )
    sp = make_sparse_spec(
        cast("constants.SparseAttnKind", kind),
        window_tokens=128,
        window_bytes_per_token=512.0,
        window_layers=tuple(range(nl)),
        select_tokens=512,
        index_heads=8,
        index_dim=128,
        kv_owners=kv_o,
        index_owners=idx_o,
        shared_kv_mqa=True,
    )
    return make_ced_profile(
        "ced-implicit-owners",
        num_layers=nl,
        ced_boundary=ced_b,
        sparse_attn=sp,
    )


def test_csa_shared_owner_and_qsa_budget_semantics() -> None:
    """Verify CSA shared-owner KV conservation and non-divisible QSA budget."""
    csa_p, csa_sp = build_csa_shared_owner_profile()
    assert not models.has_dsa_profile(csa_p)
    assert "csa" in csa_p.layer_families
    assert "dsa" not in csa_p.layer_families
    assert csa_p.index_topk == 0

    chip = make_chip()
    ctx_lo, ctx_hi, batch = 1000, 101000, 8
    exp_slope = sum(
        (o.record_elems * (o.elem_bytes or 0.0) + o.record_overhead_bytes)
        / o.record_tokens
        for o in (*csa_sp.kv_owners, *csa_sp.index_owners)
    )
    wl_lo = make_workload("decode", batch=batch, tp=1, dp=8, context=ctx_lo)
    delta_gb = measure_kv_context_delta_gb(csa_p, wl_lo, ctx_hi, chip)
    per_rank_tok = (batch * (ctx_hi - ctx_lo)) // 8
    slope = (delta_gb * BYTES_PER_GB) / per_rank_tok
    tol = (10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB) / per_rank_tok
    assert slope == pytest.approx(exp_slope, abs=tol)
    unshared = float(csa_p.num_layers * (csa_p.head_dim + csa_sp.index_dim + 8.0))
    assert slope < unshared

    nondiv_budget, compress_ratio = 1001, 4
    qsa_cfg = make_hf_config(
        "dense",
        num_layers=4,
        text_overrides={
            "indexer_budget": nondiv_budget,
            "indexer_compress_ratio": compress_ratio,
        },
    )
    qsa_hf = models.parse_hf_config_profile(qsa_cfg, name="qsa-nondiv")
    assert qsa_hf.sparse_attn is not None
    expected_select = (nondiv_budget // compress_ratio + 1) * compress_ratio - 1
    assert qsa_hf.sparse_attn.select_tokens == expected_select


def test_sparse_saturation_monotonicity_and_zero_window() -> None:
    """Verify SWA flatness, QSA/MSA saturation slopes, and zero-window gate."""
    fast_io = make_chip(
        hbm_bw_bytes_per_s=UNBOUNDED_RATE, vector_f32_ops_per_s=UNBOUNDED_RATE
    )
    contexts = (128, 2048, 32768, 262144)
    cases = build_saturation_test_profiles()
    swa_p = cases[0][0]
    for prof, cap in cases:
        vals = [
            scope_map(
                advisor.evaluate_scopes(
                    prof, _zwl("decode", batch=8, tp=8, context=c), fast_io
                )
            )["per_op"].compute_us
            for c in contexts
        ]
        for a, b in pairwise(vals):
            assert b >= a
        if prof is swa_p:
            assert vals[0] == pytest.approx(vals[-1])
        else:
            at_cap = scope_map(
                advisor.evaluate_scopes(
                    prof, _zwl("decode", batch=8, tp=8, context=cap), fast_io
                )
            )["per_op"].compute_us
            assert at_cap > vals[0]
            s1 = (vals[2] - at_cap) / (contexts[2] - cap)
            s2 = (vals[3] - vals[2]) / (contexts[3] - contexts[2])
            s_tol = US_TOL2 / (contexts[2] - cap) + US_TOL2 / (
                contexts[3] - contexts[2]
            )
            assert s1 == pytest.approx(s2, abs=s_tol)

    sp0 = make_sparse_spec(
        "msa", window_tokens=0, select_tokens=512, window_bytes_per_token=1024.0
    )
    p0 = make_msa_profile("msa-win0", sparse_attn=sp0)
    p1 = make_msa_profile(
        "msa-win0-layers", sparse_attn=replace(sp0, window_layers=tuple(range(12)))
    )
    wl = _zwl("decode", batch=4, tp=4, context=4096)
    e0 = scope_map(advisor.evaluate_scopes(p0, wl, make_hbm_chip()))["per_op"]
    e1 = scope_map(advisor.evaluate_scopes(p1, wl, make_hbm_chip()))["per_op"]
    assert e0.hbm_us == pytest.approx(e1.hbm_us)


@pytest.mark.parametrize("kind", ["qsa", "csa", "msa"])
@pytest.mark.parametrize("phase", ["decode", "prefill", "verify", "mixed"])
def test_sparse_kind_x_phase_bounds_vector_and_vmem(
    kind: constants.SparseAttnKind, phase: advisor.Phase
) -> None:
    """Verify band order, vector op billing, gather>=strict, and VMEM sharding."""
    chip, vector_chip, hbm_chip = make_chip(), make_vector_chip(), make_hbm_chip()
    prof = (
        make_qsa_profile()
        if kind == "qsa"
        else (make_csa_profile() if kind == "csa" else make_msa_profile())
    )
    is_pf = phase in ("prefill", "mixed")
    wl = _zwl(
        phase,
        batch=1 if phase == "prefill" else 8,
        isl=4096,
        chunk_size=1024 if is_pf else 0,
        spec_tokens=3 if phase in ("verify", "mixed") else 0,
        tp=8,
        context=8192,
    )
    ests = advisor.evaluate_scopes(prof, wl, chip)
    ctx = _build_scope_context(prof, wl, chip)
    assert ctx.sparse.dsa_kv_gather_bytes >= ctx.sparse.dsa_kv_strict_bytes
    for est in ests:
        if est.feasible:
            assert est.step_floor_strict_us <= est.step_bound_us
            assert est.step_bound_us <= est.step_achievable_us
    no_sp = models.finalize_model_profile(
        replace(prof, sparse_attn=None, ced_boundary=0)
    )
    sp_vec = scope_map(advisor.evaluate_scopes(prof, wl, vector_chip))[
        "per_op"
    ].compute_us
    ns_vec = scope_map(advisor.evaluate_scopes(no_sp, wl, vector_chip))[
        "per_op"
    ].compute_us
    assert sp_vec > ns_vec
    assert prof.sparse_attn is not None
    if prof.sparse_attn.kv_owners and phase == "prefill":
        doubled = models.finalize_model_profile(
            replace(
                prof,
                sparse_attn=replace(
                    prof.sparse_attn, select_tokens=2 * prof.sparse_attn.select_tokens
                ),
            )
        )
        h_base = scope_map(advisor.evaluate_scopes(prof, wl, hbm_chip))["per_op"].hbm_us
        h_dbl = scope_map(advisor.evaluate_scopes(doubled, wl, hbm_chip))[
            "per_op"
        ].hbm_us
        assert h_dbl > h_base


def test_msa_verify_mixed_and_prefill_query_blocks() -> None:
    """Verify prefill query blocks, verify, mixed phase, and batch scaling."""
    hbm_chip = make_hbm_chip()
    rec_elems, sel_tok = 512, 512
    csa_sp = make_sparse_spec(
        "csa",
        select_tokens=sel_tok,
        kv_owners=(
            make_cache_owner(0, record_elems=rec_elems, elem_bytes=1.0, users=(0,)),
        ),
    )
    p = make_profile(
        "gather-qblk",
        num_layers=2,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=8,
        head_dim=64,
        sparse_attn=csa_sp,
    )
    isl = 4096
    wl = _zwl("prefill", batch=1, isl=isl, tp=1)
    qblk = math.ceil(isl / constants.ATTN_TILE_TOKENS)
    exp_gather = qblk * sel_tok * _ceil_align_cacheline(rec_elems * 1.0)
    wt_b = 2 * 2 * (8 * 64 + 8 * 64) * 512 * constants.DTYPE_BYTES["fp8"]
    act_b = 4 * 1 * 2 * isl * 512 * constants.BF16_BYTES
    tot_b = wt_b + act_b + (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR) * exp_gather
    exp_us = round((tot_b / hbm_chip.hbm_bw_bytes_per_s) * 1e6, 2)
    est = scope_map(advisor.evaluate_scopes(p, wl, hbm_chip))["per_op"]
    assert est.hbm_us == pytest.approx(exp_us, abs=US_TOL2)

    msa_p = make_msa_profile()
    msa_sp = cast("specs.SparseAttnSpec", msa_p.sparse_attn)
    msa_attended = msa_sp.window_tokens + msa_sp.select_tokens
    msa_rec_bytes = (
        constants.ATTN_TILE_TOKENS * 2 * msa_p.head_dim * constants.DTYPE_BYTES["fp8"]
    )
    msa_rec_chunks = msa_attended / constants.ATTN_TILE_TOKENS
    verify_batch, verify_spec = 4, 3
    verify_blk = verify_batch * math.ceil(
        (verify_spec + 1) / constants.MSA_VERIFY_BLOCK_TOKENS
    )
    mixed_chunk = 512
    mixed_blk = verify_blk + math.ceil(mixed_chunk / constants.ATTN_TILE_TOKENS)
    wl_v = _zwl(
        "verify", batch=verify_batch, spec_tokens=verify_spec, tp=4, context=16384
    )
    wl_m = _zwl(
        "mixed",
        batch=verify_batch,
        spec_tokens=verify_spec,
        isl=2048,
        chunk_size=mixed_chunk,
        tp=4,
        context=16384,
    )
    assert _build_scope_context(msa_p, wl_v, hbm_chip).dsa_kv_gather_bytes == (
        pytest.approx(msa_p.num_layers * verify_blk * msa_rec_chunks * msa_rec_bytes)
    )
    assert _build_scope_context(msa_p, wl_m, hbm_chip).dsa_kv_gather_bytes == (
        pytest.approx(msa_p.num_layers * mixed_blk * msa_rec_chunks * msa_rec_bytes)
    )
    b1 = _build_scope_context(
        msa_p, _zwl("decode", batch=4, tp=4, context=16384), hbm_chip
    )
    b2 = _build_scope_context(
        msa_p, _zwl("decode", batch=8, tp=4, context=16384), hbm_chip
    )
    assert b2.dsa_kv_gather_bytes == pytest.approx(2.0 * b1.dsa_kv_gather_bytes)


def test_sparse_vmem_sharding_swa_zero_select_and_disagg_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VMEM index sharding, SWA indexer pricing, and disagg wire bytes."""
    nh, kvh, hd, hid, idim, tp = 16, 8, 128, 512, 64, 8
    idx_o = (make_cache_owner(0, record_elems=idim, elem_bytes=1.0, users=(0, 1)),)
    win_b = float(2 * kvh * hd * constants.DTYPE_BYTES["fp8"])
    p_win = make_profile(
        "csa-win-vmem",
        num_layers=2,
        hidden_size=hid,
        num_attention_heads=nh,
        num_kv_heads=kvh,
        head_dim=hd,
        sparse_attn=make_sparse_spec(
            "csa",
            window_tokens=256,
            window_bytes_per_token=win_b,
            index_heads=32,
            index_dim=idim,
            index_owners=idx_o,
        ),
    )
    dec_wl = make_workload("decode", batch=4, tp=tp, kv_split=1)
    vm = vmem.compute_per_token_vmem_bytes(p_win, dec_wl)
    loc_ah, loc_kvh = nh // tp, kvh // tp
    base_b = 2 * (2 * loc_ah + 2 * loc_kvh) * hd + 4 * loc_ah * hd
    exp_win_vmem = base_b + (math.ceil(32 / tp) + 1) * idim * constants.BF16_BYTES
    assert vm["attn_scratch_bytes"] == exp_win_vmem

    p_no_idx = models.finalize_model_profile(
        replace(
            p_win,
            name="csa-win-noids",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", p_win.sparse_attn), index_owners=()
            ),
        )
    )
    assert (
        vmem.compute_per_token_vmem_bytes(p_no_idx, dec_wl)["attn_scratch_bytes"]
        == base_b
    )
    ctx_w = _build_scope_context(
        p_win, _zwl("decode", batch=4, tp=tp, context=4096), make_chip()
    )
    assert ctx_w.sparse.indexer_k_read_bytes > 0.0

    # Disagg wire bytes: CSA, QSA, and zero-window dense fallback.
    tpu7x, isl = make_chip(), constants.DEFAULT_PREFILL_ISL
    csa_p, csa_sp = build_csa_shared_owner_profile()
    _unit_preset(monkeypatch, csa_p.name)
    exp_csa_w = (
        sum(
            (isl / o.record_tokens)
            * (o.record_elems * (o.elem_bytes or 0.0) + o.record_overhead_bytes)
            for o in (*csa_sp.kv_owners, *csa_sp.index_owners)
        )
        + len(csa_sp.window_layers)
        * min(isl, csa_sp.window_tokens)
        * csa_sp.window_bytes_per_token
        + float(csa_sp.kv_owner_ring_bytes_per_req)
    )
    csa_h = advisor.advise_regimes(csa_p, tpu7x).disagg_handoff
    assert csa_h is not None
    assert csa_h.state_wire_mb == 0.0
    assert csa_h.kv_wire_mb == pytest.approx(exp_csa_w / BYTES_PER_MB, abs=HANDOFF_TOL2)

    qsa_p = make_qsa_profile()
    _unit_preset(monkeypatch, qsa_p.name)
    qsa_sp = cast("specs.SparseAttnSpec", qsa_p.sparse_attn)
    exp_qsa_w = qsa_p.num_attention_layers * (
        isl * 2.0 * qsa_p.num_kv_heads * qsa_p.head_dim * constants.DTYPE_BYTES["fp8"]
        + (isl / float(qsa_sp.index_compress_ratio))
        * qsa_sp.index_dim
        * float(constants.FP32_BYTES)
    )
    qsa_h = advisor.advise_regimes(qsa_p, tpu7x).disagg_handoff
    assert qsa_h is not None
    assert qsa_h.kv_wire_mb == pytest.approx(exp_qsa_w / BYTES_PER_MB, abs=HANDOFF_TOL2)
    kv_wire_b, state_wire_b = roofline.compute_disagg_wire_payload_bytes(qsa_p, isl)
    assert kv_wire_b == pytest.approx(exp_qsa_w)
    assert state_wire_b == 0.0

    # Zero-window keeps dense wire bytes even when window_layers is populated.
    zw_base = make_profile(
        "zero-win-disagg",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=4,
        num_kv_heads=4,
        head_dim=128,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            "qsa",
            window_tokens=0,
            window_layers=(0, 1, 2, 3),
            window_bytes_per_token=512.0,
        ),
    )
    _unit_preset(monkeypatch, zw_base.name)
    exp_dense_w = 4 * isl * 2 * 4 * 128 * float(constants.BF16_BYTES)
    zw_h = advisor.advise_regimes(zw_base, tpu7x).disagg_handoff
    assert zw_h is not None
    assert zw_h.kv_wire_mb == pytest.approx(
        exp_dense_w / BYTES_PER_MB, abs=HANDOFF_TOL2
    )


def test_sparse_vector_ops_exact_and_msa_int4_disagg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact sparse vector op math and INT4 MSA disagg wire payload."""
    vector_chip = make_vector_chip()
    msa_p = make_msa_profile()
    msa_sp = cast("specs.SparseAttnSpec", msa_p.sparse_attn)
    batch_dec, tp_dec, dcp_dec, ctx_dec = 8, 8, 4, 8192
    wl = _zwl("decode", batch=batch_dec, tp=tp_dec, dcp=dcp_dec, context=ctx_dec)
    ctx = _build_scope_context(msa_p, wl, vector_chip)
    scanned_local = msa_p.num_layers * (ctx_dec / dcp_dec)
    loc_idx_h = vmem.local_sparse_index_scoring_heads(msa_sp, tp_dec, dcp_dec)
    exp_radix = (
        constants.INDEXER_RADIX_PASSES
        * constants.INDEXER_RADIX_PASS_VEC_OPS
        * batch_dec
        * scanned_local
    )
    exp_pre = (
        constants.INDEXER_HEAD_REDUCE_VEC_OPS * loc_idx_h
        + constants.INDEXER_SCALE_VEC_OPS
    ) * batch_dec * scanned_local + exp_radix
    attended = msa_sp.window_tokens + msa_sp.select_tokens
    sel_pad = (
        math.ceil((attended / dcp_dec) / constants.ATTN_TILE_TOKENS)
        * constants.ATTN_TILE_TOKENS
    )
    nh_local = msa_p.num_attention_heads // tp_dec
    h_dcp = nh_local * dcp_dec
    kvh_local = vmem.wide_dcp_kv_heads_per_rank(
        msa_p.num_kv_heads, tp_dec, dcp_dec, msa_p.dcp_span
    )
    kv_tok_width = 2 * msa_p.head_dim
    exp_unpack = (
        msa_p.num_layers
        * batch_dec
        * constants.DSA_UNPACK_MASK_VEC_OPS
        * sel_pad
        * (kv_tok_width * kvh_local)
    )
    exp_dsa = exp_unpack + msa_p.num_layers * batch_dec * (
        constants.DSA_SOFTMAX_VEC_OPS * h_dcp * sel_pad
        + constants.DSA_OUTPUT_RESCALE_VEC_OPS * h_dcp * msa_p.head_dim
        + constants.DCP_LSE_MERGE_VEC_OPS * dcp_dec * nh_local * msa_p.head_dim
    )
    assert ctx.vec_ops_pre_dsa_extra == pytest.approx(exp_pre)
    assert ctx.vec_ops_dsa == pytest.approx(exp_dsa)
    assert ctx.sparse.vec_ops_indexer_radix == pytest.approx(exp_radix)

    # INT4 MSA disagg payload includes per-token scale page tiles.
    win_b = float(
        2 * msa_p.num_kv_heads * msa_p.head_dim * constants.DTYPE_BYTES["fp8"]
    )
    msa_int4 = models.finalize_model_profile(
        replace(
            msa_p,
            name="msa-int4-disagg",
            kv_dtype="int4_per_token_head",
            sparse_attn=replace(
                msa_sp,
                window_bytes_per_token=win_b,
                window_layers=tuple(range(msa_p.num_attention_layers)),
            ),
        )
    )
    _unit_preset(monkeypatch, msa_int4.name)
    handoff = advisor.advise_regimes(msa_int4, make_chip()).disagg_handoff
    assert handoff is not None
    handoff_isl = constants.DEFAULT_PREFILL_ISL
    scale_groups = math.ceil(
        msa_int4.num_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS
    )
    kv_wire_b = (
        msa_int4.num_attention_layers
        * handoff_isl
        * (
            msa_int4.num_kv_heads
            * 2
            * msa_int4.head_dim
            * constants.DTYPE_BYTES["int4_per_token_head"]
            + scale_groups * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
        )
    )
    idx_wire_b = (
        msa_int4.num_attention_layers
        * handoff_isl
        * (
            msa_sp.index_kv_heads
            * msa_sp.index_dim
            * constants.DTYPE_BYTES["int4_per_token_head"]
            + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
        )
    )
    win_wire_b = (
        msa_int4.num_attention_layers * min(handoff_isl, msa_sp.window_tokens) * win_b
    )
    exp_wire_mb = round((kv_wire_b + idx_wire_b + win_wire_b) / 1e6, 2)
    assert handoff.kv_wire_mb == pytest.approx(exp_wire_mb, abs=HANDOFF_TOL2)


@pytest.mark.parametrize(
    ("tp", "dcp", "pcp"), [(4, 1, 1), (8, 4, 1), (8, 8, 1), (4, 1, 2)]
)
def test_sparse_sharding_dcp_pcp_indexer_and_ring_comm(
    tp: int, dcp: int, pcp: int
) -> None:
    """Verify QSA/CSA/MSA sharding conservation across TP, DCP, PCP, and PP."""
    tpu7x, matmul_chip = make_chip(), make_chip("matmul")
    msa_p, qsa_p = make_msa_profile(), make_qsa_profile()
    assert msa_p.sparse_attn is not None
    assert qsa_p.sparse_attn is not None

    exp_heads = max(1, math.ceil(msa_p.sparse_attn.index_heads / max(1, tp // dcp)))
    assert (
        vmem.local_sparse_index_scoring_heads(msa_p.sparse_attn, tp, dcp) == exp_heads
    )
    assert (
        vmem.local_sparse_index_scoring_heads(qsa_p.sparse_attn, tp, dcp)
        == qsa_p.sparse_attn.index_heads
    )

    if dcp > 1:
        ctx_lo_len, ctx_hi_len = 8192, 16384
        wl_lo = _zwl("decode", batch=8, tp=tp, dcp=dcp, context=ctx_lo_len)
        wl_hi = replace(wl_lo, context=ctx_hi_len)
        ctx_lo = _build_scope_context(msa_p, wl_lo, matmul_chip)
        ctx_hi = _build_scope_context(msa_p, wl_hi, matmul_chip)
        assert ctx_hi.dcp_hops > 0
        sp_m = msa_p.sparse_attn
        global_idx_delta = (
            2.0
            * msa_p.num_layers
            * 8
            * sp_m.index_heads
            * sp_m.index_dim
            * (ctx_hi_len - ctx_lo_len)
        )
        assert tp * (ctx_hi.flops_dense - ctx_lo.flops_dense) >= global_idx_delta
        wl_d1 = _zwl("decode", batch=8, tp=tp, dcp=1, context=16384)
        c_d = scope_map(advisor.evaluate_scopes(msa_p, wl_hi, tpu7x))["per_op"].comm_us
        c_1 = scope_map(advisor.evaluate_scopes(msa_p, wl_d1, tpu7x))["per_op"].comm_us
        assert c_d > c_1
        exp_split = 2
        assert (
            _build_scope_context(
                msa_p, replace(wl_hi, kv_split=exp_split), tpu7x
            ).kv_state.token_split_divisor
            >= exp_split
        )

    if pcp > 1:
        wl_p1 = _zwl("prefill", batch=1, isl=4096, chunk_size=1024, tp=tp, pcp=1)
        wl_p = replace(wl_p1, pcp=pcp)
        ctx_p1 = _build_scope_context(qsa_p, wl_p1, tpu7x)
        ctx_p = _build_scope_context(qsa_p, wl_p, tpu7x)
        assert ctx_p.pcp_ring_time > 0.0
        assert _build_scope_context(msa_p, wl_p, tpu7x).pcp_ring_time > 0.0
        assert ctx_p.kv_cache_read_bytes < ctx_p1.kv_cache_read_bytes


def test_qsa_tp_replication_and_csa_pp_zero_users() -> None:
    """Verify QSA indexer replication delta and PP stage with 0 indexer users."""
    tpu7x = make_chip()
    qsa_p = make_qsa_profile(
        num_layers=2,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
    )
    w_tp1 = scope_map(
        advisor.evaluate_scopes(
            qsa_p, make_workload("decode", batch=4, tp=1, context=1024), tpu7x
        )
    )["per_op"].step_weight_gb
    w_tp4 = scope_map(
        advisor.evaluate_scopes(
            qsa_p, make_workload("decode", batch=4, tp=4, context=1024), tpu7x
        )
    )["per_op"].step_weight_gb
    saved = (
        2 * (3 / 4) * 2048 * 2 * (16 * 128 + 4 * 128) * constants.DTYPE_BYTES["fp8"]
    ) / BYTES_PER_GB
    assert (w_tp1 - w_tp4) == pytest.approx(saved, abs=WT_TOL2)

    # Gap: PP stage with 0 indexer users still pays owner weights; owner_count=None.
    idx_o = (make_cache_owner(0, record_elems=128, elem_bytes=1.0, users=(4, 5, 6, 7)),)
    csa_sp = make_sparse_spec(
        "csa",
        window_tokens=128,
        window_bytes_per_token=512.0,
        window_layers=tuple(range(8)),
        select_tokens=512,
        index_heads=32,
        index_dim=128,
        index_owners=idx_o,
        shared_kv_mqa=True,
    )
    p_with = make_profile(
        "pp-zero-user",
        num_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        sparse_attn=csa_sp,
    )
    p_without = models.finalize_model_profile(
        replace(
            p_with,
            name="pp-no-idx",
            sparse_attn=replace(csa_sp, index_heads=0, index_dim=0, index_owners=()),
        )
    )
    wl_pp2 = make_workload("decode", batch=4, tp=1, pp=2, context=4096)
    s0_w = _ScopeContextBuilder(
        p_with,
        wl_pp2,
        tpu7x,
        _StageEvalTarget(
            stage_slice=roofline.build_stage_plan(p_with, wl_pp2).stages[0]
        ),
    ).build()
    s0_wo = _ScopeContextBuilder(
        p_without,
        wl_pp2,
        tpu7x,
        _StageEvalTarget(
            stage_slice=roofline.build_stage_plan(p_without, wl_pp2).stages[0]
        ),
    ).build()
    exp_owner_b = 2048 * (1 * 128 + 32) * float(constants.BF16_BYTES)
    assert s0_w.local_indexer_layers == 0
    assert (s0_w.w_static - s0_wo.w_static) == pytest.approx(exp_owner_b)
    _, k_tot_none, k_lay_none = _sparse_indexer_proj_params(
        csa_sp, p_with, 1, 0, owner_count=None
    )
    assert k_tot_none == k_lay_none


def test_replication_int4_turboquant_csa_ring_and_gap_fallbacks() -> None:
    """Verify replication, INT4 tiles, TurboQuant MQA, CSA ring, and kvh=0."""
    tpu7x = make_chip()
    wl_dec = make_workload("decode", batch=4, tp=4, context=4096)
    p_rep = make_msa_profile(num_kv_heads=8, head_dim=128)
    for rep, exp_m in (("per_rank", 1.0), ("tp_sharded", 0.25), ("kv_head_group", 2.0)):
        own = make_cache_owner(
            0,
            record_tokens=1.0,
            record_elems=256,
            elem_bytes=1.0,
            record_overhead_bytes=8.0,
            replication=cast("constants.SparseCacheReplication", rep),
        )
        cfg = ("fp8", 1.0, 4, 2, False)
        assert roofline.owner_record_bytes(own, p_rep, wl_dec, cfg) == pytest.approx(
            (256.0 + 8.0) * exp_m
        )

    # _owner_stored_tokens_per_record fallbacks for index_head_dim and kv_lora_rank.
    mla_p = make_profile(
        "mla-fallback",
        num_layers=2,
        hidden_size=1024,
        num_attention_heads=8,
        num_kv_heads=8,
        head_dim=128,
        kv_lora_rank=256,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        index_head_dim=64,
    )
    own_idx = make_cache_owner(0, record_tokens=8.0, record_elems=256)
    assert _owner_stored_tokens_per_record(
        own_idx, mla_p, 1.0, 1, is_index=True
    ) == pytest.approx(4.0)
    own_kv = make_cache_owner(0, record_tokens=8.0, record_elems=288 * 2)
    assert _owner_stored_tokens_per_record(
        own_kv, mla_p, 1.0, 1, is_index=False
    ) == pytest.approx(2.0)

    # INT4 scale tiles past INT4_SCALE_PAGE_MAX_KV_HEADS & CSA compressed records.
    csa_p, csa_sp = build_csa_shared_owner_profile()
    int4_csa = advisor.resolve_model_profile(csa_p, kv_dtype="int4_per_token_head")
    comp_kv = replace(csa_sp.kv_owners[0], elem_bytes=None)
    exp_csa_int4 = 512 * 0.5 + 4.0 + constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    assert roofline.owner_record_bytes(
        comp_kv, int4_csa, wl_dec, ("int4_per_token_head", 0.5, 1, 1, False)
    ) == pytest.approx(exp_csa_int4)
    p_int4 = advisor.resolve_model_profile(
        make_msa_profile(num_kv_heads=8, head_dim=128), kv_dtype="int4_per_token_head"
    )
    d_int4 = measure_kv_context_delta_gb(
        p_int4, make_workload("decode", batch=8, tp=1, context=1024), 8192, tpu7x
    )
    assert d_int4 > 0.0
    tq_mqa_64 = roofline.turboquant_slot_bytes(128, 64, shared_kv_mqa=True)
    tq_mqa_16 = roofline.turboquant_slot_bytes(128, 16, shared_kv_mqa=True)
    assert tq_mqa_64 == pytest.approx(80.0)
    assert tq_mqa_16 == pytest.approx(128.0)

    # CSA window PCP ring comm + MLA 4-bit rejection + pure-linear num_kv_heads=0.
    win_p = make_csa_profile()
    win_sp = win_p.sparse_attn
    assert win_sp is not None
    wl_pcp = _zwl("prefill", batch=1, isl=4096, chunk_size=1024, tp=2, pcp=2)
    win_kv_tok = sum(
        (o.record_elems * float(o.elem_bytes or 1.0) + o.record_overhead_bytes)
        / o.record_tokens
        for o in win_sp.kv_owners
    )
    win_ring_tok = len(win_sp.window_layers) * win_sp.window_bytes_per_token
    exp_pre_ring = (512.0 * win_kv_tok + 128.0 * win_ring_tok) / (
        tpu7x.ici_link_bw_bytes_per_s
    )
    assert _build_scope_context(win_p, wl_pcp, tpu7x).pcp_ring_time == pytest.approx(
        exp_pre_ring
    )

    mla_b = make_profile(
        "mla-no4bit",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
    )
    for dt4 in sorted(constants.KV_ONLY_DTYPES):
        with pytest.raises(errors.MegakernelConfigError, match=r"does not support MLA"):
            vmem.validate_advise_inputs(
                replace(mla_b, kv_dtype=dt4), make_workload("decode", batch=8, tp=8)
            )

    pure_lin = make_profile(
        "pure-lin-kvh0",
        num_layers=4,
        num_attention_layers=0,
        num_linear_layers=4,
        linear_key_heads=8,
        linear_value_heads=8,
        hidden_size=1024,
        num_attention_heads=8,
        num_kv_heads=0,
        head_dim=128,
    )
    assert compute_decoder_param_count(pure_lin) > 0
    assert advisor.evaluate_scopes(
        pure_lin, make_workload("prefill", batch=1, isl=1024, tp=2, pcp=2), tpu7x
    )


def test_shared_kv_mqa_without_olora_halves_kv_weights() -> None:
    """Verify shared_kv_mqa halves KV weights when o_lora_rank == kv_lora_rank == 0."""
    nl, hid, nh, kvh, hd = 4, 2048, 16, 2, 128
    base_kw: dict[str, object] = {
        "num_layers": nl,
        "hidden_size": hid,
        "num_attention_heads": nh,
        "num_kv_heads": kvh,
        "head_dim": hd,
        "o_lora_rank": 0,
        "kv_lora_rank": 0,
        "weight_dtype": "bf16",
        "kv_dtype": "bf16",
    }
    win_b = float(2 * kvh * hd * constants.BF16_BYTES)
    p_std = make_profile(
        "mqa-false-no-olora",
        sparse_attn=make_sparse_spec(
            "csa", window_tokens=128, window_bytes_per_token=win_b, shared_kv_mqa=False
        ),
        **base_kw,
    )
    p_mqa = make_profile(
        "mqa-true-no-olora",
        sparse_attn=make_sparse_spec(
            "csa", window_tokens=128, window_bytes_per_token=win_b, shared_kv_mqa=True
        ),
        **base_kw,
    )
    wl, chip = make_workload("decode", batch=1, tp=1, context=128), make_chip()
    ctx_std = _build_scope_context(p_std, wl, chip)
    ctx_mqa = _build_scope_context(p_mqa, wl, chip)
    exp_saved_bytes = nl * hid * kvh * hd * constants.BF16_BYTES
    assert (ctx_std.w_static - ctx_mqa.w_static) == pytest.approx(exp_saved_bytes)
    e_std = scope_map(advisor.evaluate_scopes(p_std, wl, chip))["per_op"].step_weight_gb
    e_mqa = scope_map(advisor.evaluate_scopes(p_mqa, wl, chip))["per_op"].step_weight_gb
    assert (e_std - e_mqa) == pytest.approx(exp_saved_bytes / BYTES_PER_GB, abs=WT_TOL2)


def _assert_ced_subchannel_strict_scaling(
    phase: advisor.Phase,
    execution: constants.ExecutionMode,
    vector_chip: advisor.ChipSpec,
) -> None:
    """Verify subchannel CED scaling, collective prior, and MoE strict floor."""
    zero_lat = make_chip(**ZERO_LAT_CHIP_KW)
    sub_p = make_ced_profile(
        "ced-sub-vec",
        num_layers=16,
        ced_boundary=8,
        weight_block_k=32,
        moe_intermediate_size=1024,
        num_experts=32,
        top_k=2,
        num_moe_layers=16,
        expert_dtype="fp8",
    )
    wl_b1 = _zwl(
        phase, execution=execution, batch=1, isl=4096, chunk_size=1, tp=8, ep=8
    )
    ctx_v = _build_scope_context(sub_p, wl_b1, vector_chip)
    ctx_0 = _build_scope_context(sub_p, wl_b1, zero_lat)
    est_v = scope_map(advisor.evaluate_scopes(sub_p, wl_b1, vector_chip))["per_op"]
    b_vec = est_v.compute_us
    b_ar = scope_map(advisor.evaluate_scopes(sub_p, wl_b1, zero_lat))["per_op"].comm_us
    vec_rate = vector_chip.vector_f32_ops_per_s
    dense_rmsnorm_ops = (
        constants.RMSNORM_RESIDUAL_VEC_OPS_PER_ELEM
        * ctx_v.active_tokens
        * ctx_v.ced_token_scale
        * (sub_p.hidden_size / wl_b1.tp)
        * ctx_v.local_attn_layers
    )
    vec_ops_dense = dense_rmsnorm_ops + ctx_v.vec_ops_pre_dsa_extra + ctx_v.vec_ops_dsa
    dense_sub_s = (
        (
            constants.SUBCHANNEL_VPU_OPS_PER_BLOCK
            * ctx_v.active_tokens
            * ctx_v.ced_token_scale
            * ctx_v.weights.base_dense_params
        )
        / sub_p.weight_block_k
    ) / vec_rate
    miss_p = (1.0 - min(1.0, sub_p.top_k / sub_p.num_experts)) ** (
        ctx_v.active_tokens * ctx_v.ced_token_scale * ctx_v.ep_dp
    )
    e_hit = max(1.0, ctx_v.experts_local * (1.0 - miss_p))
    routed_b = ctx_v.local_moe_layers * e_hit * ctx_v.exp_bytes
    moe_sub_s = min(
        routed_b / (constants.VECTOR_MAX_ELEMENTS_PER_WORD * vec_rate),
        (ctx_v.flops_moe / sub_p.weight_block_k) / vec_rate,
    )
    exp_vec_us = (
        vec_ops_dense / vec_rate
        + dense_sub_s
        + (
            2.0
            * ctx_v.local_moe_layers
            * ctx_v.active_tokens
            * ctx_v.ced_token_scale
            * (2 * sub_p.num_experts + 3 * sub_p.top_k + 3 * sub_p.hidden_size)
        )
        / vec_rate
        + moe_sub_s
    ) * 1e6
    exp_ar_us = (
        ctx_0.num_ar * ctx_0.ar_transfer_time_s
        + (2.0 * ctx_0.num_ar * ctx_0.token_residual_bytes * ctx_0.ced_token_scale)
        / ctx_0.bw_hbm
    ) * 1e6
    t_eff_s = max(0.0, ctx_v.active_tokens * ctx_v.ced_token_scale * ctx_v.ep_dp)
    tok_scale = min(1.0, t_eff_s)
    e_strict = min(
        float(ctx_v.experts_local),
        max(
            tok_scale,
            sub_p.top_k * tok_scale * ctx_v.experts_local / sub_p.num_experts,
        ),
    )
    exp_strict_gb = (
        ctx_v.w_static + ctx_v.local_moe_layers * e_strict * ctx_v.exp_bytes
    ) / BYTES_PER_GB
    assert b_vec == pytest.approx(exp_vec_us, abs=US_TOL2)
    assert b_ar == pytest.approx(exp_ar_us, abs=US_TOL2)
    assert est_v.step_weight_strict_gb == pytest.approx(exp_strict_gb, abs=WT_TOL2)
    if execution == "ced":
        ctx_c = _build_scope_context(sub_p, wl_b1, zero_lat)
        assert ctx_c.ced_token_scale < 1.0
        full_ar = scope_map(
            advisor.evaluate_scopes(sub_p, replace(wl_b1, execution="full"), zero_lat)
        )["per_op"].comm_us
        assert b_ar == pytest.approx(ctx_c.ced_token_scale * full_ar, abs=US_TOL2)
        t_eff = ctx_c.active_tokens * ctx_c.ced_token_scale * ctx_c.ep_dp
        if phase == "prefill":
            assert t_eff < 1.0


@pytest.mark.parametrize("phase", ["prefill", "mixed"])
@pytest.mark.parametrize("execution", ["full", "ced"])
@pytest.mark.parametrize("chunk_size", [0, 256])
@pytest.mark.parametrize("pp", [1, 2])
def test_ced_scaling_implicit_owners_moe_and_pp(
    phase: advisor.Phase,
    execution: constants.ExecutionMode,
    chunk_size: int,
    pp: int,
) -> None:
    """Verify CED scaling across phase, chunk_size, PP, users=(), and MoE floors."""
    tpu7x, vector_chip = make_chip(), make_vector_chip()
    imp_p = _build_implicit_ced_profile()
    wl = _zwl(
        phase,
        execution=execution,
        batch=1,
        isl=4096,
        chunk_size=chunk_size,
        tp=1,
        pp=pp,
    )
    ests = advisor.evaluate_scopes(imp_p, wl, tpu7x)
    ctx = _build_scope_context(imp_p, wl, tpu7x)
    assert ctx.sparse.dsa_kv_gather_bytes >= ctx.sparse.dsa_kv_strict_bytes
    for est in ests:
        assert est.step_floor_strict_us <= est.step_bound_us

    if execution == "ced":
        full_wl = replace(wl, execution="full")
        full_ests = advisor.evaluate_scopes(imp_p, full_wl, tpu7x)
        if pp == 1:
            assert (
                scope_map(ests)["per_op"].act_hbm_mb
                < scope_map(full_ests)["per_op"].act_hbm_mb
            )
        pp_tot = roofline.evaluate_pipeline_stage_totals(imp_p, wl, tpu7x, ests)[
            "per_op"
        ]
        full_pp_tot = roofline.evaluate_pipeline_stage_totals(
            imp_p, full_wl, tpu7x, full_ests
        )["per_op"]
        assert pp_tot.e2e_bound_us > 0.0
        assert pp_tot.e2e_bound_us < full_pp_tot.e2e_bound_us

    if chunk_size == 0 and pp == 1:
        _assert_ced_subchannel_strict_scaling(phase, execution, vector_chip)

    if pp == 2 and execution == "ced" and phase == "prefill":
        st1 = roofline.build_stage_plan(imp_p, wl).stages[1]
        st1_ctx = roofline._ScopeContextBuilder(
            imp_p, wl, tpu7x, roofline._StageEvalTarget(st1)
        ).build()
        eff_s, eff_g = (0.5, 2.5) if chunk_size == 0 else (0.09375, 0.1875)
        unit_b = 1.5 * 512.0 * 512.0
        assert st1_ctx.sparse.dsa_kv_strict_bytes == pytest.approx(eff_s * unit_b)
        assert st1_ctx.sparse.dsa_kv_gather_bytes == pytest.approx(eff_g * unit_b)


def test_ced_owner_precedence_guards_and_cli_forwarding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify owner precedence, CED guards, row reduction checks, and forwarding."""
    csa_b, base_sp = build_csa_shared_owner_profile()
    wp = models.finalize_model_profile(
        replace(
            csa_b,
            name="csa-partial-win",
            ced_boundary=20,
            sparse_attn=replace(
                base_sp, window_tokens=128, window_layers=tuple(range(20, 35))
            ),
        )
    )
    isl, exp_win = 4096, 128
    # Owner layer 20 -> isl; non-owner inside [20, 35) -> window; outside -> 1.
    assert vmem.ced_decoder_rows_for_layer(wp, 20, isl) == isl
    assert vmem.ced_decoder_rows_for_layer(wp, 21, isl) == exp_win
    assert vmem.ced_decoder_rows_for_layer(wp, 36, isl) == 1

    # Gap: ced_has_potential_row_reduction on qsa, msa, and dense (sparse=None).
    assert vmem.ced_has_potential_row_reduction(wp) is True
    assert (
        vmem.ced_has_potential_row_reduction(
            replace(make_qsa_profile(), ced_boundary=2)
        )
        is False
    )
    assert (
        vmem.ced_has_potential_row_reduction(
            replace(make_msa_profile(), ced_boundary=2)
        )
        is False
    )
    assert (
        vmem.ced_has_potential_row_reduction(make_profile("dense-ced", ced_boundary=2))
        is False
    )

    # Unfinalized qsa/msa with ced_boundary > 0 rejected by validate_advise_inputs.
    for sp_kind in ("qsa", "msa"):
        bad_unfin = make_profile(
            f"unfin-{sp_kind}",
            finalize=False,
            num_attention_layers=8,
            num_moe_layers=0,
            ced_boundary=2,
            sparse_attn=make_sparse_spec(
                cast("constants.SparseAttnKind", sp_kind), window_tokens=64
            ),
        )
        with pytest.raises(errors.MegakernelConfigError, match="ced"):
            vmem.validate_advise_inputs(
                bad_unfin, make_workload("prefill", isl=1024, tp=1)
            )

    # Zero-savings CED prefill rejection & requested.execution decode forwarding.
    no_red_ced = make_ced_profile(
        "zero-save-ced",
        sparse_attn=make_sparse_spec(
            "csa",
            window_tokens=128,
            window_bytes_per_token=512.0,
            window_layers=tuple(range(8)),
            kv_owners=(
                make_cache_owner(
                    0, record_elems=512, elem_bytes=1.0, users=tuple(range(8))
                ),
            ),
        ),
    )
    with pytest.raises(errors.MegakernelConfigError, match="zero CED savings"):
        vmem.validate_advise_inputs(
            no_red_ced, make_workload("prefill", execution="ced", isl=64, tp=1)
        )
    mixed_no_red = replace(
        make_workload("mixed", batch=4, isl=1024, chunk_size=16, tp=1, execution="ced"),
        prefix_hit_rate=0.95,
    )
    with pytest.raises(errors.MegakernelConfigError, match="zero CED savings"):
        vmem.validate_advise_inputs(no_red_ced, mixed_no_red)

    # Verify requested.execution is forwarded into _select_layouts_for_target.
    sel = _select_layouts_for_target(
        _EvalTarget(wp, make_chip()),
        make_workload("prefill", execution="full", tp=1, isl=1024),
        ParallelismSearchOptions(phase="prefill", execution="ced"),
    )
    assert sel.decode.execution == "ced"
    with pytest.raises(errors.MegakernelConfigError, match="execution"):
        ParallelismSearchOptions(execution=cast("constants.ExecutionMode", "bad"))

    # CLI execution=ced + pcp>1 failure before advise call.
    model_id = "synthetic-ced-auto-tp"
    register_synthetic_config(
        monkeypatch,
        tmp_path,
        model_id,
        make_hf_config("csa", num_layers=8, ced_boundary=4, sliding_window=128),
    )
    _patch_proxy_map(
        monkeypatch, models, "REGISTERED_MODEL_ALIASES", {model_id: model_id}
    )
    calls: list[object] = []
    monkeypatch.setattr(
        cli, "advise", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    with pytest.raises(errors.MegakernelConfigError, match=r"pcp > 1"):
        cli.main(
            [
                "--model",
                model_id,
                "--phase",
                "prefill",
                "--pcp",
                "2",
                "--execution",
                "ced",
                "--json",
            ]
        )
    assert not calls


# HF & preset sparse parser checks and fail-closed guards.


@pytest.mark.parametrize(
    ("overrides", "err_match"),
    [
        ({"kv_source_layer_ids": 123}, "kv_source_layer_ids"),
        (
            {"linear_attn_config": {"full_attn_layers": 123}},
            "full_attn_layers",
        ),
        (
            {"kv_source_layer_ids": [0], "index_source_layer_ids": 123},
            "index_source_layer_ids",
        ),
        ({"kv_source_layer_ids": [0], "compress_ratios": [-1] * 8}, "compress_ratios"),
        (
            {"kv_source_layer_ids": [0], "candidate_source_layer_id": 8},
            "candidate_source_layer_id",
        ),
        ({"kv_source_layer_ids": [0], "ced_boundary": 8}, "ced_boundary"),
        (
            {"indexer_budget": 128, "indexer_kv_heads": 8, "indexer_n_heads": 4},
            "index_kv_heads",
        ),
        (
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_disable_index_value": [0, 2],
                }
            },
            "sparse_disable_index_value",
        ),
        ({"kv_source_layer_ids": [0], "compress_ratios": ["bad"]}, "compress_ratios"),
        ({"kv_source_layer_ids": [8]}, "kv_source_layer_ids"),
        ({"kv_source_layer_ids": [0, 0]}, "kv_source_layer_ids"),
        ({"kv_source_layer_ids": [0], "compress_ratios": [2, 2]}, "compress_ratios"),
        (
            {
                "kv_source_layer_ids": [0, 4],
                "compress_ratios": [2, 2, 2, 2, 0, 0, 0, 0],
            },
            "compress_ratios",
        ),
        ({"indexer_budget": 128, "ced_boundary": 2}, "ced_boundary"),
        ({"ced_boundary": 8}, "ced_boundary"),
        ({"ced_boundary": -1}, "ced_boundary"),
        ({"indexer_budget": -1}, "indexer_budget"),
        (
            {"indexer_budget": 128, "indexer_compress_ratio": 0},
            "indexer_compress_ratio",
        ),
        ({"indexer_budget": 128, "indexer_n_heads": 0}, "indexer_n_heads"),
        ({"kv_source_layer_ids": [0], "index_head_dim": 0}, "index_head_dim"),
        ({"kv_source_layer_ids": [0], "indexer_budget": 64}, "Conflicting sparse"),
        ({"sparse_attention_config": "bad"}, "sparse_attention_config"),
        (
            {"sparse_attention_config": {"sparse_block_size": 128}},
            "use_sparse_attention",
        ),
        (
            {"sparse_attention_config": {"use_sparse_attention": "false"}},
            "use_sparse_attention",
        ),
        (
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_block_size": 0,
                }
            },
            "sparse_block_size",
        ),
        (
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_attention_freq": [],
                }
            },
            "sparse_attention_freq",
        ),
        (
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_attention_freq": [-1, 1],
                }
            },
            "sparse_attention_freq",
        ),
        (
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_attention_freq": [0, 0, 0, 0],
                }
            },
            "sparse_attention_freq",
        ),
        (
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_score_type": "   ",
                }
            },
            "sparse_score_type",
        ),
        (
            {
                "sparse_attention_config": {"use_sparse_attention": True},
                "ced_boundary": 2,
            },
            "ced_boundary",
        ),
    ],
)
def test_hf_sparse_parser_rejections(
    overrides: dict[str, object], err_match: str
) -> None:
    """Verify HF sparse parser rejects malformed QSA/CSA/MSA/CED configs."""
    cfg = make_hf_config("dense", num_layers=8, text_overrides=overrides)
    with pytest.raises(models.UnsupportedArchitectureError, match=re.escape(err_match)):
        models.parse_hf_config_profile(cfg, name="bad-hf-sparse")


def test_hf_sparse_happy_paths_and_preset_parser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify valid HF QSA/CSA/MSA parsing, CED default, and preset errors."""
    csa_cfg = make_hf_config(
        "csa",
        num_layers=4,
        text_overrides={
            "kv_source_layer_ids": [0],
            "compress_ratios": [2, 2, 2, 2, 0, 0],
            "num_key_value_heads": 1,
            "o_lora_rank": 512,
            "o_groups": 4,
        },
    )
    p_csa = models.parse_hf_config_profile(csa_cfg, name="csa-trailing")
    assert p_csa.sparse_attn is not None
    assert p_csa.sparse_attn.shared_kv_mqa is True
    assert p_csa.sparse_attn.kv_owners[0].users == (0, 1, 2, 3)

    msa_cfg = make_hf_config(
        "moe",
        num_layers=8,
        text_overrides={
            "model_type": "qwen3_5_moe",
            "moe_layer_freq": [0, 1, 0, 1, 0, 1, 0, 1],
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_block_size": 128,
                "sparse_topk_blocks": 4,
                "sparse_init_block": 2,
                "sparse_local_block": 3,
                "sparse_num_index_heads": 4,
                "sparse_index_dim": 128,
                "sparse_disable_index_value": [1, 0, 1, 0, 0, 0, 0, 0],
                "sparse_score_type": "sigmoid",
            },
        },
    )
    p_msa = models.parse_hf_config_profile(msa_cfg, name="msa-happy")
    assert p_msa.dcp_span == "tp_group"
    exp_msa_sel = 5 * 128
    assert cast("specs.SparseAttnSpec", p_msa.sparse_attn).select_tokens == exp_msa_sel

    monkeypatch.setattr(
        models,
        "SUPPORTED_MODEL_TYPES",
        models.SUPPORTED_MODEL_TYPES | {"deepseek_v41"},
    )
    dsv_cfg = make_hf_config("csa", num_layers=40, sliding_window=128)
    dsv_cfg["model_type"] = "deepseek_v41"
    cast("dict[str, object]", dsv_cfg["text_config"])["model_type"] = "deepseek_v41"
    exp_ced_b = 20
    assert (
        models.parse_hf_config_profile(dsv_cfg, name="dsv-half-ced").ced_boundary
        == exp_ced_b
    )

    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    for bad_entry, pat in (
        ({"sparse_attn": "csa"}, "sparse_attn"),
        ({"sparse_attn": {}}, "kind"),
        ({"sparse_attn": {"kind": "qsa", "typo_key": 1}}, "Unknown"),
        ({"sparse_attn": {"kind": "csa", "kv_owners": "bad"}}, "kv_owners"),
        ({"sparse_attn": {"kind": "csa", "index_owners": ["bad"]}}, "index_owners"),
    ):
        write_single_preset_json(tmp_path, bad_entry)
        with pytest.raises(errors.MegakernelConfigError, match=pat):
            models.load_model_presets()


def test_olora_with_mla_fails_closed() -> None:
    """Verify combining o_lora_rank > 0 and kv_lora_rank > 0 fails closed."""
    bad = make_profile(
        "olora-mla-bad",
        finalize=False,
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        o_lora_rank=256,
    )
    wl = make_workload("decode", batch=4, tp=4, context=1024)
    with pytest.raises(errors.MegakernelConfigError, match="o_lora_rank"):
        models.finalize_model_profile(bad)
    with pytest.raises(errors.MegakernelConfigError):
        vmem.validate_advise_inputs(bad, wl)
    hf_bad = make_hf_config(
        "dense",
        text_overrides={
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "o_lora_rank": 256,
        },
    )
    with pytest.raises(models.UnsupportedArchitectureError, match="o_lora_rank"):
        models.parse_hf_config_profile(hf_bad, name="hf-olora-mla")


# SparseAttnSpec / SparseCacheOwner / WorkloadSpec validation checks.


@pytest.mark.parametrize(
    ("builder", "err_match"),
    [
        (lambda: make_cache_owner(layer=-1), r"SparseCacheOwner\.layer"),
        (lambda: make_cache_owner(layer=0, record_tokens=0.0), r"record_tokens"),
        (lambda: make_cache_owner(layer=0, record_elems=-1), r"record_elems"),
        (lambda: make_cache_owner(layer=0, replication="bad_rep"), r"replication"),
        (lambda: make_sparse_spec("invalid"), r"SparseAttnSpec\.kind"),
        (
            lambda: make_sparse_spec("msa", index_heads=4, index_kv_heads=3),
            r"index_kv_heads",
        ),
        (lambda: make_sparse_spec("csa"), r"kv_owners or a separate sliding window"),
        (lambda: make_sparse_spec("msa", window_tokens=-1), r"window_tokens"),
        (
            lambda: make_sparse_spec("msa", window_layers=[0]),
            r"tuple of non-negative ints",
        ),
        (
            lambda: make_sparse_spec("msa", kv_owners=[make_cache_owner(0)]),
            r"kv_owners",
        ),
        (lambda: make_sparse_spec("msa", kv_owners=("bad",)), r"kv_owners"),
        (lambda: make_sparse_spec("msa", index_owners=("bad",)), r"index_owners"),
        (lambda: specs.WorkloadSpec(execution="bad"), r"WorkloadSpec\.execution"),
        (
            lambda: models.ParallelLayout(tp=1, ep=1, execution="bad"),
            r"ParallelLayout\.execution",
        ),
    ],
)
def test_sparse_specs_and_workload_validation(
    builder: Callable[[], object], err_match: str
) -> None:
    """Verify sparse specs, workload, and ParallelLayout reject invalid inputs."""
    with pytest.raises(errors.MegakernelConfigError, match=err_match):
        builder()


def test_sparse_profile_bounds_scope_count_and_cli_flags() -> None:
    """Verify profile scalar checks, FusionScope count, and CLI flags."""
    scope_count = 4
    assert len(get_args(specs.FusionScope)) == scope_count

    base = make_profile(
        "bounds-base",
        num_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
    )
    wl = make_workload("decode", batch=8, tp=4, context=2048)
    for bad_p in (
        replace(base, dcp_span=cast("constants.DcpSpan", "bad")),
        replace(base, o_groups=0),
        replace(base, o_lora_rank=-1),
        replace(base, expert_weight_block_k=-1),
        replace(base, ced_boundary=-1),
        replace(base, ced_boundary=8),
    ):
        with pytest.raises(errors.MegakernelConfigError):
            models.finalize_model_profile(bad_p)
        with pytest.raises(errors.MegakernelConfigError):
            vmem.validate_advise_inputs(bad_p, wl)

    with pytest.raises(errors.MegakernelConfigError, match="--execution"):
        cli.main(["--model", "qwen3.5-397b", "--phase", "decode", "--execution", "ced"])
    assert "--execution" in cli.FLAG_APPLICABILITY_TABLE["calibrate"]


def test_turboquant_sparse_owner_mixed_moe_ced_and_pcp_edges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Close remaining TurboQuant owner, mixed MoE CED, mixed PCP, and ref gaps."""
    tpu7x = make_chip()
    # TurboQuant owner_record_bytes for KV and index owners + mixed-phase window PCP.
    csa_p, csa_sp = build_csa_shared_owner_profile()
    tq_csa = advisor.resolve_model_profile(csa_p, kv_dtype="turboquant_4bit_nc")
    wl_dec = make_workload("decode", batch=4, tp=1, context=1024)
    kv_o = replace(csa_sp.kv_owners[0], elem_bytes=None)
    idx_o = replace(csa_sp.index_owners[0], elem_bytes=None)
    exp_tq_kv = (
        roofline.turboquant_slot_bytes(512, wl_dec.kv_page_size, shared_kv_mqa=True)
        + 4.0
    )
    assert roofline.owner_record_bytes(
        kv_o, tq_csa, wl_dec, ("turboquant_4bit_nc", 0.5, 1, 1, False)
    ) == pytest.approx(exp_tq_kv)
    assert roofline.owner_record_bytes(
        idx_o, tq_csa, wl_dec, ("turboquant_4bit_nc", 0.5, 1, 1, True)
    ) == pytest.approx(132.0)
    wl_mx_pcp = _zwl(
        "mixed", batch=4, isl=2048, chunk_size=512, spec_tokens=3, tp=2, pcp=2
    )
    csa_kv_tok = sum(
        (o.record_elems * float(o.elem_bytes or 1.0) + o.record_overhead_bytes)
        / o.record_tokens
        for o in csa_sp.kv_owners
    )
    csa_win_tok = len(csa_sp.window_layers) * csa_sp.window_bytes_per_token
    exp_mx_ring = (256.0 * csa_kv_tok + 128.0 * csa_win_tok) / (
        tpu7x.ici_link_bw_bytes_per_s
    )
    assert _build_scope_context(csa_p, wl_mx_pcp, tpu7x).pcp_ring_time == pytest.approx(
        exp_mx_ring
    )

    # Mixed MoE + dense CED scaling inside one stage & QSA zero indexer layers.
    mix_ced = make_ced_profile(
        "mix-moe-ced",
        num_layers=8,
        num_moe_layers=4,
        moe_intermediate_size=1024,
        num_experts=16,
        top_k=2,
        ced_boundary=4,
    )
    assert (
        _build_scope_context(
            mix_ced, _zwl("prefill", execution="ced", batch=1, isl=4096, tp=1), tpu7x
        ).ced_token_scale
        < 1.0
    )
    qsa_zero_p = make_qsa_profile(num_attention_layers=0, num_linear_layers=12)
    assert _sparse_indexer_proj_params(
        cast("specs.SparseAttnSpec", qsa_zero_p.sparse_attn), qsa_zero_p, 1, 0
    ) == (0.0, 0.0, 0.0)

    # Layer ref OOB/dups, preset valid/typo owners, and zero-reduction CED execution.
    base = make_profile(
        "ref-check",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
    )
    for bad_sp in (
        make_sparse_spec("msa", window_tokens=64, window_layers=(4,)),
        make_sparse_spec("msa", window_tokens=64, window_layers=(0, 0)),
        make_sparse_spec("csa", kv_owners=(make_cache_owner(4),)),
        make_sparse_spec("csa", kv_owners=(make_cache_owner(0), make_cache_owner(0))),
    ):
        with pytest.raises(errors.MegakernelConfigError):
            models.finalize_model_profile(replace(base, sparse_attn=bad_sp))

    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    write_single_preset_json(
        tmp_path,
        {"sparse_attn": {"kind": "csa", "kv_owners": [{"layer": 0, "typo_key": 1}]}},
    )
    with pytest.raises(errors.MegakernelConfigError, match="Unknown"):
        models.load_model_presets()
    write_single_preset_json(
        tmp_path, {"sparse_attn": {"kind": "csa", "kv_owners": [{"layer": 0}]}}
    )
    assert "demo-model" in models.load_model_presets()[0]

    assert not vmem.ced_has_potential_row_reduction(
        make_profile("no-ced-b", ced_boundary=0)
    )
    csa_no_idx_cfg = make_hf_config(
        "csa", num_layers=4, text_overrides={"index_source_layer_ids": None}
    )
    assert (
        cast(
            "specs.SparseAttnSpec",
            models.parse_hf_config_profile(
                csa_no_idx_cfg, name="csa-no-idx"
            ).sparse_attn,
        ).index_owners
        == ()
    )
    with pytest.raises(errors.MegakernelConfigError, match="zero CED savings"):
        vmem.validate_advise_inputs(
            make_profile(
                "no-ced-wl",
                num_layers=4,
                hidden_size=512,
                num_attention_heads=4,
                num_kv_heads=2,
                head_dim=64,
            ),
            make_workload("prefill", execution="ced", isl=1024, tp=1),
        )


def test_shared_kv_mqa_homogeneous_turboquant_and_kv_bytes() -> None:
    """Verify shared_kv_mqa scales homogeneous owners, TurboQuant, and kv_bytes."""
    p_f = make_profile(
        "msa-mqa-f",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=128,
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec("msa", select_tokens=512, shared_kv_mqa=False),
    )
    p_t = models.finalize_model_profile(
        replace(
            p_f,
            name="msa-mqa-t",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", p_f.sparse_attn), shared_kv_mqa=True
            ),
        )
    )
    assert p_f.sparse_attn is not None
    assert p_t.sparse_attn is not None
    owners_f, _ = vmem.synthesize_homogeneous_owners(
        p_f.sparse_attn, p_f, p_f.num_layers
    )
    owners_t, _ = vmem.synthesize_homogeneous_owners(
        p_t.sparse_attn, p_t, p_t.num_layers
    )
    assert owners_t[0].record_elems == owners_f[0].record_elems // 2

    wl = make_workload("decode", batch=4, tp=1, context=4096)
    p_tq_f = models.resolve_precision(p_f, {"kv_dtype": "turboquant_4bit_nc"})
    p_tq_t = models.resolve_precision(p_t, {"kv_dtype": "turboquant_4bit_nc"})
    tq_cfg = ("turboquant_4bit_nc", 0.5, 1, 2, False)
    assert roofline.owner_record_bytes(
        owners_t[0], p_tq_t, wl, tq_cfg
    ) < roofline.owner_record_bytes(owners_f[0], p_tq_f, wl, tq_cfg)

    for kv_dt in ("fp8", "turboquant_4bit_nc", "int4_per_token_head"):
        pf_dt = models.resolve_precision(p_f, {"kv_dtype": kv_dt})
        pt_dt = models.resolve_precision(p_t, {"kv_dtype": kv_dt})
        kv_b = constants.DTYPE_BYTES[kv_dt]
        assert (
            roofline.kv_bytes_per_token(pt_dt, wl, 2, kv_b, 1)[1]
            < roofline.kv_bytes_per_token(pf_dt, wl, 2, kv_b, 1)[1]
        )


def test_sparse_kv_gather_aligns_unaligned_record_to_cacheline() -> None:
    """Verify unaligned sparse KV records round up to 128B cacheline for gather."""
    hbm_chip = make_hbm_chip()
    unaligned_rec_b, sel_tok, isl = 516, 512, 4096
    aligned_rec_b = _ceil_align_cacheline(unaligned_rec_b)
    assert aligned_rec_b > unaligned_rec_b
    csa_sp = make_sparse_spec(
        "csa",
        select_tokens=sel_tok,
        kv_owners=(
            make_cache_owner(
                0, record_elems=unaligned_rec_b, elem_bytes=1.0, users=(0,)
            ),
        ),
    )
    p = make_profile(
        "gather-unaligned",
        num_layers=2,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=8,
        head_dim=64,
        sparse_attn=csa_sp,
    )
    wl = _zwl("prefill", batch=1, isl=isl, tp=1)
    qblk = math.ceil(isl / constants.ATTN_TILE_TOKENS)
    exp_gather = qblk * sel_tok * aligned_rec_b
    ctx = _build_scope_context(p, wl, hbm_chip)
    assert ctx.sparse.dsa_kv_gather_bytes == pytest.approx(exp_gather)


def test_ced_scale_factors_honor_dense_prefix_moe() -> None:
    """Verify CED scale splits dense prefix layers before MoE layers."""
    total_layers, moe_layers, ced_b, win_tok, isl = 16, 14, 8, 128, 4096
    dense_prefix = total_layers - moe_layers
    p = make_profile(
        "dense-prefix-ced",
        num_layers=total_layers,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=4096,
        num_experts=16,
        top_k=2,
        moe_intermediate_size=1024,
        num_moe_layers=moe_layers,
        layer_families=("dense_prefix_moe",),
        ced_boundary=ced_b,
        sparse_attn=make_sparse_spec(
            "csa",
            window_tokens=win_tok,
            window_bytes_per_token=512.0,
            window_layers=tuple(range(total_layers)),
            select_tokens=512,
            kv_owners=(make_cache_owner(0, users=tuple(range(total_layers))),),
        ),
    )
    chip = make_chip()
    wl_ced = make_workload("prefill", batch=1, isl=isl, tp=1, execution="ced")
    wl_full = make_workload("prefill", batch=1, isl=isl, tp=1, execution="full")
    ctx_ced = _build_scope_context(p, wl_ced, chip)
    ctx_full = _build_scope_context(p, wl_full, chip)
    enc_moe = ced_b - dense_prefix
    dec_moe = moe_layers - enc_moe
    exp_moe = (enc_moe + dec_moe * (win_tok / isl)) / moe_layers
    assert (ctx_ced.step_flops.flops_moe / ctx_full.step_flops.flops_moe) == (
        pytest.approx(exp_moe)
    )
    wl_ep_ced = make_workload(
        "prefill", batch=1, isl=isl, tp=1, ep=8, dp=8, execution="ced"
    )
    wl_ep_full = make_workload(
        "prefill", batch=1, isl=isl, tp=1, ep=8, dp=8, execution="full"
    )
    ep_ced = _build_scope_context(p, wl_ep_ced, chip)
    ep_full = _build_scope_context(p, wl_ep_full, chip)
    assert ep_ced.ced_moe_scale == pytest.approx(exp_moe)
    assert ep_ced.ced_moe_scale < ep_ced.ced_token_scale
    assert (ep_ced.a2a_time / ep_full.a2a_time) == pytest.approx(exp_moe)
    wl_tp_ced = make_workload("prefill", batch=1, isl=isl, tp=8, execution="ced")
    wl_tp_full = make_workload("prefill", batch=1, isl=isl, tp=8, execution="full")
    tp_ced = _build_scope_context(p, wl_tp_ced, chip)
    tp_full = _build_scope_context(p, wl_tp_full, chip)
    assert (tp_ced.ar_transfer_time_s / tp_full.ar_transfer_time_s) == pytest.approx(
        tp_ced.ced_token_scale
    )


def test_vmem_o_lora_incompatible_with_mla_error() -> None:
    """Verify vmem validation flags o_lora_rank > 0 combined with kv_lora_rank > 0."""
    bad = make_profile(
        "vmem-olora-mla-bad",
        finalize=False,
        num_layers=4,
        num_attention_layers=4,
        num_moe_layers=0,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        o_lora_rank=256,
    )
    wl = make_workload("decode", batch=4, tp=4, context=1024)
    reasons, has_hard = vmem.collect_validation_reasons(bad, wl)
    assert has_hard is True
    assert "o_lora_incompatible_with_mla" in reasons
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"o_lora_rank \(256\) unsupported with kv_lora_rank \(512\)",
    ):
        vmem.validate_advise_inputs(bad, wl)
    with pytest.raises(errors.MegakernelConfigError, match="o_lora_rank"):
        advisor.evaluate_scopes(bad, wl, make_chip())


def test_ced_non_dense_prefix_hetero_moe_pricing() -> None:
    """Verify proportional CED MoE scaling when dense_prefix_moe is absent."""
    total_layers, moe_layers, ced_b, win_tok, isl = 16, 10, 8, 128, 4096
    csa_sp = make_sparse_spec(
        "csa",
        window_tokens=win_tok,
        window_bytes_per_token=512.0,
        window_layers=tuple(range(total_layers)),
        select_tokens=512,
        kv_owners=(make_cache_owner(0, users=tuple(range(total_layers))),),
    )

    def _make_ced_hetero(name: str, families: tuple[str, ...]) -> models.ModelProfile:
        """Build a heterogeneous MoE CSA profile with explicit layer families."""
        return make_profile(
            name,
            num_layers=total_layers,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            intermediate_size=4096,
            num_experts=16,
            top_k=2,
            moe_intermediate_size=1024,
            num_moe_layers=moe_layers,
            layer_families=families,
            ced_boundary=ced_b,
            sparse_attn=csa_sp,
        )

    p_non_prefix = _make_ced_hetero(
        "non-dense-prefix-hetero-moe", ("mla", "moe", "dense_mlp")
    )
    p_dense_prefix = _make_ced_hetero(
        "dense-prefix-hetero-moe", ("mla", "moe", "dense_mlp", "dense_prefix_moe")
    )
    chip = make_chip()
    wl_ced = make_workload("prefill", batch=1, isl=isl, tp=1, execution="ced")
    wl_full = make_workload("prefill", batch=1, isl=isl, tp=1, execution="full")
    ratio_non_prefix = (
        _build_scope_context(p_non_prefix, wl_ced, chip).step_flops.flops_moe
        / _build_scope_context(p_non_prefix, wl_full, chip).step_flops.flops_moe
    )
    ratio_dense_prefix = (
        _build_scope_context(p_dense_prefix, wl_ced, chip).step_flops.flops_moe
        / _build_scope_context(p_dense_prefix, wl_full, chip).step_flops.flops_moe
    )
    enc_moe = max(
        moe_layers - (total_layers - ced_b),
        min(ced_b, math.ceil(moe_layers * ced_b / total_layers)),
    )
    exp_non_prefix = (enc_moe + (moe_layers - enc_moe) * (win_tok / isl)) / moe_layers
    assert ratio_non_prefix == pytest.approx(exp_non_prefix)
    assert ratio_non_prefix > ratio_dense_prefix


@pytest.mark.parametrize(("dcp", "kv_split"), [(2, 1), (1, 2)])
def test_csa_rejects_dcp_or_kv_split(dcp: int, kv_split: int) -> None:
    """Verify CSA rejects either dcp > 1 or kv_split > 1 while allowing (1, 1)."""
    csa = make_csa_profile()
    chip = make_chip()
    bad_wl = make_workload("decode", batch=8, tp=8, dcp=dcp, kv_split=kv_split)
    reasons, has_hard = vmem.collect_validation_reasons(csa, bad_wl, chip)
    assert has_hard is True
    assert "csa_dcp_unsupported" in reasons
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        vmem.validate_advise_inputs(csa, bad_wl, chip)
    ok_wl = make_workload("decode", batch=8, tp=8, dcp=1, kv_split=1)
    assert vmem.collect_validation_reasons(csa, ok_wl, chip) == ([], False)
    vmem.validate_advise_inputs(csa, ok_wl, chip)


def test_ced_dense_prefix_moe_pp2_boundary_clamps_non_moe_scale() -> None:
    """Verify dense_prefix_moe clamps enc_moe so non_moe_s stays in [0, 1]."""
    total_layers, moe_layers, ced_b, win_tok, isl = 16, 12, 6, 128, 4096
    p = make_profile(
        "dense-prefix-pp2-clamp",
        num_layers=total_layers,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=4096,
        num_experts=16,
        top_k=2,
        moe_intermediate_size=1024,
        num_moe_layers=moe_layers,
        layer_families=("dense_prefix_moe",),
        ced_boundary=ced_b,
        sparse_attn=make_sparse_spec(
            "csa",
            window_tokens=win_tok,
            window_bytes_per_token=512.0,
            window_layers=tuple(range(total_layers)),
            select_tokens=512,
            kv_owners=(make_cache_owner(0, users=tuple(range(total_layers))),),
        ),
    )
    chip = make_chip()
    wl_pp2 = _zwl("prefill", batch=1, isl=isl, tp=1, pp=2, execution="ced")
    plan = roofline.build_stage_plan(p, wl_pp2)
    b0 = roofline._ScopeContextBuilder(
        p, wl_pp2, chip, _StageEvalTarget(stage_slice=plan.stages[0])
    )
    scale0 = b0._build_ced_scale_factors()
    assert 0.0 <= scale0.non_moe <= 1.0
    assert 0.0 <= scale0.moe <= 1.0
    assert scale0.non_moe == pytest.approx(1.0)

    # Explicit StageSlice where lm > (s + enc_l - moe_start) + dec_l still clamps.
    explicit_stage = roofline.StageSlice(
        stage_index=0,
        start_layer=0,
        end_layer=10,
        num_layers=10,
        attn_layers=10,
        moe_layers=7,
        linear_layers=0,
        indexer_layers=0,
        ced_encoder_layers=6,
        ced_decoder_layers=4,
    )
    b_exp = roofline._ScopeContextBuilder(
        p,
        _zwl("prefill", batch=1, isl=isl, tp=1, execution="ced"),
        chip,
        _StageEvalTarget(stage_slice=explicit_stage),
    )
    scale_exp = b_exp._build_ced_scale_factors()
    assert 0.0 <= scale_exp.non_moe <= 1.0
    assert 0.0 <= scale_exp.moe <= 1.0
    assert scale_exp.non_moe == pytest.approx(1.0)


def test_sparse_idx_owners_zero_users_rejected() -> None:
    """Verify compress_ratios giving an index owner zero users is rejected."""
    bad_cfg = make_hf_config(
        "csa",
        num_layers=4,
        text_overrides={
            "kv_source_layer_ids": [0],
            "index_source_layer_ids": [0, 2],
            "compress_ratios": [1, 1, 0, 0],
        },
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match="index_source_layer_ids"
    ):
        models.parse_hf_config_profile(bad_cfg, name="csa-idx-zero-users")


def test_advise_regimes_preserves_explicit_layout_execution_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit layout execution persists unless base_workload overrides it."""
    ced_p = make_ced_profile("ced-layout-exec")
    _unit_preset(monkeypatch, ced_p.name)
    chip = make_chip()
    sweep_ced = advisor.advise_regimes(
        ced_p,
        chip,
        options=advisor.RegimeSweepOptions(
            layout=models.ParallelLayout(tp=1, ep=1, execution="ced")
        ),
    )
    sweep_full = advisor.advise_regimes(
        ced_p,
        chip,
        options=advisor.RegimeSweepOptions(
            layout=models.ParallelLayout(tp=1, ep=1, execution="full")
        ),
    )
    assert sweep_ced.parallelism.execution == "ced"
    assert sweep_full.parallelism.execution == "full"
    pf_ced = next(e for e in sweep_ced.regimes if e.phase == "prefill")
    pf_full = next(e for e in sweep_full.regimes if e.phase == "prefill")
    assert pf_ced.workload["layout_execution"] == "ced"
    assert pf_full.workload["layout_execution"] == "full"
    assert pf_ced.step_bound_us < pf_full.step_bound_us

    # Explicit base_workload.execution overrides layout.execution in both directions.
    sweep_override_full = advisor.advise_regimes(
        ced_p,
        chip,
        options=advisor.RegimeSweepOptions(
            layout=models.ParallelLayout(tp=1, ep=1, execution="ced"),
            base_workload=specs.WorkloadSpec(execution="full"),
        ),
    )
    assert sweep_override_full.parallelism.execution == "full"
    pf_ov_full = next(e for e in sweep_override_full.regimes if e.phase == "prefill")
    assert pf_ov_full.workload["execution"] == "full"
    assert pf_ov_full.step_bound_us == pytest.approx(pf_full.step_bound_us)
    sweep_override_ced = advisor.advise_regimes(
        ced_p,
        chip,
        options=advisor.RegimeSweepOptions(
            layout=models.ParallelLayout(tp=1, ep=1, execution="full"),
            base_workload=specs.WorkloadSpec(execution="ced"),
        ),
    )
    assert sweep_override_ced.parallelism.execution == "ced"
    pf_ov_ced = next(e for e in sweep_override_ced.regimes if e.phase == "prefill")
    assert pf_ov_ced.workload["execution"] == "ced"
    assert pf_ov_ced.step_bound_us == pytest.approx(pf_ced.step_bound_us)


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("index_topk", 512),
        ("index_head_dim", 128),
        ("index_n_heads", 32),
        ("num_indexer_layers", 4),
        ("kv_compress_factor", 0.5),
    ],
)
def test_finalize_model_profile_rejects_conflicting_sparse_and_legacy_fields(
    field_name: str, field_value: float
) -> None:
    """Verify finalize_model_profile rejects legacy DSA fields with sparse_attn."""
    csa_p, _ = build_csa_shared_owner_profile()
    bad_p = replace(csa_p, **{field_name: field_value})
    with pytest.raises(errors.MegakernelConfigError, match=field_name):
        models.finalize_model_profile(bad_p)


def test_dense_gqa_pcp_ring_uses_kvh_local_under_kv_heads_dcp() -> None:
    """Verify dense GQA PCP ring uses kvh_local when dcp_span='kv_heads'."""
    kv_heads, tp_deg, pcp_deg, dcp_deg = 4, 8, 2, 4
    base_kw: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": 2048,
        "num_attention_heads": 32,
        "num_kv_heads": kv_heads,
        "head_dim": 128,
    }
    p_kvh = make_profile("gqa-pcp-kvh", dcp_span="kv_heads", **base_kw)
    p_tpg = make_profile("gqa-pcp-tpg", dcp_span="tp_group", **base_kw)
    wl = _zwl(
        "mixed",
        batch=4,
        isl=2048,
        chunk_size=512,
        tp=tp_deg,
        pcp=pcp_deg,
        dcp=dcp_deg,
    )
    chip = make_chip()
    ctx_kvh = _build_scope_context(p_kvh, wl, chip)
    ctx_tpg = _build_scope_context(p_tpg, wl, chip)
    # Under dcp_span='kv_heads', kvh_local = ceil(4 / (8//4)) = 2 vs proj_kvh = 1.
    assert ctx_kvh.pcp_ring_time == pytest.approx(2.0 * ctx_tpg.pcp_ring_time)


def test_msa_vmem_indexer_query_scratch_uses_kv_split_scoring_heads() -> None:
    """Verify MSA VMEM indexer query scratch scales with kv_split scoring heads."""
    idx_heads, idx_dim, tp_deg, dcp_deg, sel_tok = 8, 128, 8, 4, 2048
    msa_sp = make_sparse_spec(
        "msa",
        window_tokens=128,
        select_tokens=sel_tok,
        index_heads=idx_heads,
        index_kv_heads=1,
        index_dim=idx_dim,
    )
    msa_p = make_msa_profile("msa-vmem-scoring", sparse_attn=msa_sp)
    wl_split = make_workload("decode", batch=8, tp=tp_deg, dcp=dcp_deg, context=8192)
    wl_nosplit = make_workload("decode", batch=8, tp=tp_deg, dcp=1, context=8192)
    v_split = vmem.compute_per_token_vmem_bytes(msa_p, wl_split)
    v_nosplit = vmem.compute_per_token_vmem_bytes(msa_p, wl_nosplit)
    # With tp=8, dcp=4 (kv_split=4): scoring heads=4 vs 1 at dcp=1 (+3 * 128 * 2 B).
    kvh_delta = vmem.wide_dcp_kv_heads_per_rank(
        msa_p.num_kv_heads, tp_deg, dcp_deg, msa_p.dcp_span
    ) - vmem.wide_dcp_kv_heads_per_rank(msa_p.num_kv_heads, tp_deg, 1, msa_p.dcp_span)
    idx_h_delta = vmem.local_sparse_index_scoring_heads(
        msa_sp, tp_deg, dcp_deg
    ) - vmem.local_sparse_index_scoring_heads(msa_sp, tp_deg, 1)
    exp_attn_delta = (
        4 * kvh_delta * msa_p.head_dim
        + idx_h_delta * idx_dim * constants.BF16_BYTES
        + constants.WORD_ALIGN_BYTES * (math.ceil(sel_tok / dcp_deg) - sel_tok)
    )
    assert v_split["attn_scratch_bytes"] - v_nosplit["attn_scratch_bytes"] == (
        pytest.approx(exp_attn_delta)
    )


def test_cli_single_run_prefill_execution_ced_beats_full(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI single prefill run with --execution ced beats --execution full."""
    model_id = "synthetic-cli-ced-prefill"
    register_synthetic_config(
        monkeypatch,
        tmp_path,
        model_id,
        make_hf_config(
            "csa",
            num_layers=8,
            ced_boundary=4,
            sliding_window=128,
            text_overrides={"num_key_value_heads": 8},
        ),
    )
    _patch_proxy_map(
        monkeypatch, models, "REGISTERED_MODEL_ALIASES", {model_id: model_id}
    )
    _unit_preset(monkeypatch, model_id)
    base_args = [
        "--model",
        model_id,
        "--phase",
        "prefill",
        "--batch",
        "2",
        "--isl",
        "4096",
        "--json",
    ]
    for extra in (["--tp", "8"], []):
        assert cli.main([*base_args, *extra, "--execution", "ced"]) == 0
        ced_rep = json.loads(capsys.readouterr().out)
        assert cli.main([*base_args, *extra, "--execution", "full"]) == 0
        full_rep = json.loads(capsys.readouterr().out)
        ced_sc = {s["scope"]: s for s in ced_rep["scopes"]}["per_op"]
        full_sc = {s["scope"]: s for s in full_rep["scopes"]}["per_op"]
        assert ced_sc["step_bound_us"] < full_sc["step_bound_us"]
        assert ced_sc["act_hbm_mb"] < full_sc["act_hbm_mb"]


def test_vmem_ced_pp2_decoder_stage_without_kv_owners() -> None:
    """Verify PP=2 CED decoder stage with no local kv_owners still lowers VMEM."""
    p = make_ced_profile("ced-pp2-dec-no-owners", num_layers=8, ced_boundary=4)
    chip = make_chip()
    wl_ced = _zwl("prefill", batch=1, isl=4096, tp=1, pp=2, execution="ced")
    wl_full = replace(wl_ced, execution="full")
    plan = roofline.build_stage_plan(p, wl_ced)
    dec_stage = plan.stages[1]
    assert dec_stage.ced_encoder_layers == 0
    assert dec_stage.ced_decoder_layers == p.num_layers // 2
    assert dec_stage.kv_owners == ()
    ctx_ced = _ScopeContextBuilder(
        p, wl_ced, chip, _StageEvalTarget(stage_slice=dec_stage)
    ).build()
    ctx_full = _ScopeContextBuilder(
        p, wl_full, chip, _StageEvalTarget(stage_slice=dec_stage)
    ).build()
    assert ctx_ced.vmem_active_tokens < ctx_full.vmem_active_tokens
    vm_ced = vmem.scope_vmem_and_ops("single_layer", ctx_ced, p, wl_ced)
    vm_full = vmem.scope_vmem_and_ops("single_layer", ctx_full, p, wl_full)
    assert vm_ced.dynamic_vmem_bytes < vm_full.dynamic_vmem_bytes


def test_legacy_dsa_prefill_gather_blocks_per_request_batch4_isl1100() -> None:
    """Verify unchunked legacy DSA prefill computes per-request gather blocks."""
    isl, batch, topk = 1100, 4, 256
    dsa_p = make_profile(
        "legacy-dsa-gather-b4",
        num_layers=2,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        index_topk=topk,
        index_head_dim=64,
        index_n_heads=8,
        num_indexer_layers=2,
    )
    wl = _zwl("prefill", batch=batch, isl=isl, chunk_size=0, tp=1)
    chip = make_hbm_chip()
    builder = roofline._ScopeContextBuilder(dsa_p, wl, chip)
    # 4 reqs * ceil(1100 / 128) = 36 blocks vs ceil(4400 / 128) = 35 pooled.
    exp_blocks = batch * math.ceil(isl / constants.ATTN_TILE_TOKENS)
    assert builder._prefill_gather_blocks() == float(exp_blocks)
    kv_b = constants.DTYPE_BYTES[dsa_p.kv_dtype.lower()]
    entry_b = roofline._align_up(
        dsa_p.kv_lora_rank * kv_b, constants.HBM_CACHELINE_BYTES
    ) + roofline._align_up(dsa_p.qk_rope_head_dim * kv_b, constants.HBM_CACHELINE_BYTES)
    ctx = _build_scope_context(dsa_p, wl, chip)
    assert ctx.dsa_kv_gather_bytes == pytest.approx(
        float(exp_blocks) * float(topk) * entry_b * float(dsa_p.num_layers)
    )


def test_ced_fused_scope_act_bytes_boundary_scaling() -> None:
    """Verify whole_step and layer_group CED act_bytes use boundary layer scales."""
    isl, win = 1024, 32
    kv_o = (make_cache_owner(0, record_tokens=1.0, record_elems=512, elem_bytes=1.0),)
    sp = make_sparse_spec(
        "csa",
        window_tokens=win,
        window_bytes_per_token=512.0,
        window_layers=tuple(range(8)),
        kv_owners=kv_o,
        shared_kv_mqa=True,
    )
    prof = make_ced_profile("ced-act-bnd", num_layers=8, ced_boundary=2, sparse_attn=sp)
    chip = make_chip()
    wl_ced = replace(
        _zwl("prefill", execution="ced", batch=1, isl=isl, tp=1), layer_groups=(3, 5)
    )
    wl_full = replace(wl_ced, execution="full")
    ctx_ced = _build_scope_context(prof, wl_ced, chip)
    ctx_full = _build_scope_context(prof, wl_full, chip)
    s_dec = win / isl
    assert ctx_ced.ced_token_scale == pytest.approx((2.0 + 6.0 * s_dec) / 8.0)
    for scope_name, exp_ratio in (
        ("per_op", ctx_ced.ced_token_scale),
        ("single_layer", ctx_ced.ced_token_scale),
        ("whole_step", (1.0 + s_dec) / 2.0),
        ("layer_group", (1.0 + s_dec + s_dec + s_dec) / 4.0),
    ):
        sc = cast("constants.FusionScope", scope_name)
        assert vmem.scope_vmem_and_ops(
            sc, ctx_ced, prof, wl_ced
        ).act_bytes == pytest.approx(
            exp_ratio * vmem.scope_vmem_and_ops(sc, ctx_full, prof, wl_full).act_bytes
        )

    # Short-tail segment_layers (3 + 3 + 2) places group boundaries at 0/2, 3/5, 6/7.
    wl_seg = replace(
        _zwl("prefill", execution="ced", batch=1, isl=isl, tp=1), segment_layers=3
    )
    wl_seg_f = replace(wl_seg, execution="full")
    ctx_seg = _build_scope_context(prof, wl_seg, chip)
    ctx_seg_f = _build_scope_context(prof, wl_seg_f, chip)
    assert vmem.scope_vmem_and_ops(
        "layer_group", ctx_seg, prof, wl_seg
    ).act_bytes == pytest.approx(
        ((1.0 + s_dec) + 4.0 * s_dec)
        / 6.0
        * vmem.scope_vmem_and_ops("layer_group", ctx_seg_f, prof, wl_seg_f).act_bytes
    )

    # PP=2 clips layer_groups=(3, 5) to stage 0 (3, 1) -> edges (0, 2) and (3, 3).
    wl_pp2 = replace(wl_ced, pp=2)
    wl_pp2_f = replace(wl_pp2, execution="full")
    st0 = roofline.build_stage_plan(prof, wl_pp2).stages[0]
    ctx_p0 = roofline._ScopeContextBuilder(
        prof, wl_pp2, chip, roofline._StageEvalTarget(st0)
    ).build()
    ctx_p0_f = roofline._ScopeContextBuilder(
        prof, wl_pp2_f, chip, roofline._StageEvalTarget(st0)
    ).build()
    assert vmem.scope_vmem_and_ops(
        "layer_group", ctx_p0, prof, wl_pp2
    ).act_bytes == pytest.approx(
        (1.0 + s_dec + s_dec + s_dec)
        / 4.0
        * vmem.scope_vmem_and_ops("layer_group", ctx_p0_f, prof, wl_pp2_f).act_bytes
    )


def test_prefill_gather_blocks_caps_by_microbatch_rows() -> None:
    """Verify unchunked prefill with microbatches > batch routes via chunked blocks."""
    dsa_p = make_profile(
        "legacy-dsa-mb4",
        num_layers=2,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        index_topk=256,
        index_head_dim=64,
        index_n_heads=8,
        num_indexer_layers=2,
    )
    wl = replace(_zwl("prefill", batch=1, isl=4096, chunk_size=0, tp=1), microbatches=4)
    builder = roofline._ScopeContextBuilder(dsa_p, wl, make_hbm_chip())
    assert builder._prefill_gather_blocks() == pytest.approx(8.0)
    # CED rows=512 sits in 1 of 4 microbatches (chunk_loc=1024): 4 * (1024/4096) = 1.0.
    assert builder._prefill_gather_blocks(512.0) == pytest.approx(1.0)


def test_csa_non_mqa_kv_owner_replication_and_record_bytes() -> None:
    """Verify non-MQA HF CSA KV owners use kv_head_group with per-head record elems."""
    cfg = {
        "index_source_layer_ids": [0],
        "index_head_dim": 128,
        "index_n_heads": 8,
        "index_topk": 256,
    }
    sp, _, _ = models._parse_hf_csa(cfg, (4, 4, 128, 0), [0])
    assert sp.shared_kv_mqa is False
    assert sp.kv_owners[0].replication == "kv_head_group"
    assert sp.kv_owners[0].record_elems == 256
    assert sp.index_owners[0].replication == "per_rank"
    prof = make_profile(
        "csa-non-mqa",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        kv_dtype="fp8",
        sparse_attn=sp,
    )
    wl = make_workload("decode", batch=4, tp=4, context=1024)
    assert roofline.owner_record_bytes(
        sp.kv_owners[0], prof, wl, ("fp8", 1.0, 4, 1, False)
    ) == pytest.approx(260.0)


def test_qsa_vmem_indexer_kv_scratch_uses_fp32_bytes() -> None:
    """Verify QSA VMEM attention scratch includes FP32 index KV element bytes."""
    qsa_p = make_qsa_profile()
    sp = qsa_p.sparse_attn
    assert sp is not None
    wl = make_workload("decode", batch=8, tp=4, context=4096)
    base_p = models.finalize_model_profile(replace(qsa_p, sparse_attn=None))
    qsa_attn = vmem.compute_per_token_vmem_bytes(qsa_p, wl)["attn_scratch_bytes"]
    base_attn = vmem.compute_per_token_vmem_bytes(base_p, wl)["attn_scratch_bytes"]
    loc_ih = vmem.local_sparse_index_scoring_heads(sp, 4, 1)
    exp_extra = (
        loc_ih * sp.index_dim * constants.BF16_BYTES
        + sp.index_kv_heads * sp.index_dim * constants.FP32_BYTES
        + constants.WORD_ALIGN_BYTES * sp.select_tokens
    )
    assert qsa_attn - base_attn == pytest.approx(exp_extra)


def test_sparse_pcp_ring_uses_kvh_local_under_kv_heads_dcp() -> None:
    """Verify sparse PCP ring uses kvh_local when dcp_span='kv_heads'."""
    base = make_qsa_profile()
    base = models.finalize_model_profile(
        replace(base, num_attention_heads=32, num_kv_heads=4, head_dim=128)
    )
    p_kvh = models.finalize_model_profile(replace(base, dcp_span="kv_heads"))
    p_tpg = models.finalize_model_profile(replace(base, dcp_span="tp_group"))
    wl = _zwl("mixed", batch=4, isl=2048, chunk_size=512, tp=8, pcp=2, dcp=4)
    chip = make_chip()
    ctx_kvh = _build_scope_context(p_kvh, wl, chip)
    ctx_tpg = _build_scope_context(p_tpg, wl, chip)
    assert ctx_kvh.pcp_ring_time == pytest.approx(2.0 * ctx_tpg.pcp_ring_time)


def test_ced_swiglu_vec_ops_split_dense_and_moe_scales() -> None:
    """Verify dense and shared-expert SwiGLU vector ops use non-MoE and MoE scales."""
    prof = models.finalize_model_profile(
        replace(
            make_ced_profile(
                "ced-swiglu-split",
                num_layers=8,
                num_moe_layers=4,
                moe_intermediate_size=1024,
                shared_expert_intermediate_size=2048,
                intermediate_size=4096,
                num_experts=16,
                top_k=2,
                ced_boundary=4,
            ),
            layer_families=("gqa", "moe", "dense_prefix_moe"),
        )
    )
    wl = _zwl("prefill", execution="ced", batch=1, isl=4096, tp=1)
    ctx = _build_scope_context(prof, wl, make_vector_chip())
    assert ctx.ced_moe_scale != pytest.approx(ctx.ced_token_scale)
    assert ctx.ced_non_moe_scale != pytest.approx(ctx.ced_token_scale)
    ev = roofline._ScopePricer("per_op", ctx, prof, wl)
    vec_ops, _ = ev._dense_vec_ops_and_rate()
    base_rmsnorm = (
        constants.RMSNORM_RESIDUAL_VEC_OPS_PER_ELEM
        * roofline.effective_residual_streams(prof)
        * (ctx.active_tokens * ctx.ced_token_scale)
        * prof.hidden_size
        * ctx.layers_local
    )
    exp_swiglu = (
        constants.SWIGLU_ACT_VEC_OPS_PER_ELEM
        * ctx.active_tokens
        * (
            ctx.ced_non_moe_scale * prof.intermediate_size * 4
            + ctx.ced_moe_scale * prof.shared_expert_intermediate_size * 4
        )
    )
    exp_total = (
        base_rmsnorm
        + exp_swiglu
        + ctx.sparse.vec_ops_pre_dsa_extra
        + ctx.weights.hc_sinkhorn_vector_ops * ctx.ced_token_scale
        + ctx.sparse.vec_ops_dsa
    )
    assert vec_ops == pytest.approx(exp_total)
