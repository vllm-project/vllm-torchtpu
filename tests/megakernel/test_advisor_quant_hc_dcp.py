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
"""Physics and parser tests for 4-bit KV, quantization, HC/mHC, and wide-DCP."""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Unpack, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    HF_SCALAR_INT_ZERO_FIELDS,
    ROUND_HALF_UNIT_ACT_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    WorkloadOverrides,
    build_scalar_int_hf_config,
    compute_decoder_param_count,
    eval_per_op,
    hf_scalar_int_invalid_cases,
    load_hf_snapshot_config,
    make_chip,
    make_hbm_chip,
    make_hf_config,
    make_profile,
    make_vector_chip,
    make_workload,
    measure_kv_context_delta_gb,
    scope_map,
)
from tests.megakernel.advisor_test_helpers import (
    make_zero_floor_workload as _zwl,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    constants,
    models,
    roofline,
    specs,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.advisor.roofline import (
    _build_scope_context,
    _prepare_scope_evaluation,
    _subchannel_dequant_strategies_s,
)
from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core.exec_spec import Tiles
from vllm_torchtpu.roofline import chips as roofline_chips

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

PARSE = models.parse_hf_config_profile
FIN = models.finalize_model_profile
RES = models.resolve_model_profile
EVAL = advisor.evaluate_scopes
ADV = advisor.advise
VB = vmem.compute_per_token_vmem_bytes
ATTN_P = roofline.compute_attention_params
DEQ = roofline.subchannel_dequant_time_s
DQ_SP = roofline.SubchannelDequantSpec
C_ERR = errors.MegakernelConfigError
U_ERR = models.UnsupportedArchitectureError
HC = specs.HyperConnectionSpec
WL = specs.WorkloadSpec
MP = models.ModelProfile
TOL2 = 2.0 * ROUND_HALF_UNIT_US
TOL4 = 4.0 * ROUND_HALF_UNIT_US


def _mxfp8_cfg() -> dict[str, object]:
    """Return synthetic MoE HF config with MXFP8 + NVFP4 expert quantization."""
    cfg = make_hf_config("moe", num_layers=8, hidden_size=2048, num_experts=16)
    cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        "moe_quant_algo": "nvfp4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "group_size": 16,
    }
    return cfg


def _pq(
    qcfg: dict[str, object],
    name: str,
    kind: Literal["dense", "moe"] = "moe",
    layers: int = 4,
    experts: int = 8,
) -> models.ModelProfile:
    """Build minimal HF config with `qcfg` and return parsed `ModelProfile`."""
    h = 512 if kind == "dense" else 2048
    cfg = make_hf_config(kind, num_layers=layers, hidden_size=h, num_experts=experts)
    cfg["quantization_config"] = qcfg
    return models.parse_hf_config_profile(cfg, name=name)


def _dwl(**kw: Unpack[WorkloadOverrides]) -> specs.WorkloadSpec:
    """Construct a decode workload with concise keyword overrides."""
    return make_workload("decode", **kw)


def test_turboquant_4bit_slot_size_no_double_count() -> None:
    """Verify packed 4-bit TurboQuant slot holds K+V+meta without 2x double count."""
    slots = {(128, 64): 144.0, (128, 16): 192.0, (256, 64): 272.0, (256, 16): 320.0}
    for (dim, page), exp in slots.items():
        assert roofline.turboquant_slot_bytes(dim, page) == pytest.approx(exp)
    ctx_lo, ctx_hi = 1024, 17408
    delta_slots = 8 * 16 * (ctx_hi - ctx_lo)
    fp8 = make_profile(head_dim=128)
    tq = replace(fp8, kv_dtype="turboquant_4bit_nc")
    chip, wl = make_chip(), _dwl(batch=16, tp=8, context=ctx_lo)
    tq_gb, fp8_gb = (
        measure_kv_context_delta_gb(p, wl, ctx_hi, chip) for p in (tq, fp8)
    )
    per_slot = (tq_gb * BYTES_PER_GB) / delta_slots
    tol = (10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB) / delta_slots
    exp_slot = slots[(128, constants.TURBOQUANT_DEFAULT_PAGE_SIZE)]
    assert per_slot == pytest.approx(exp_slot, abs=tol)
    assert per_slot < float(2 * 128 * constants.DTYPE_BYTES["fp8"])
    assert tq_gb < fp8_gb


def test_expert_weight_block_k_overrides_zero_dense_block_k() -> None:
    """Verify nonzero expert_weight_block_k activates MoE subchannel vector ops."""
    p0 = make_profile(
        "moe-k0",
        num_layers=4,
        num_moe_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        moe_intermediate_size=1024,
        num_experts=16,
        top_k=2,
        expert_dtype="nvfp4",
        expert_weight_block_k=0,
    )
    p16 = models.finalize_model_profile(replace(p0, expert_weight_block_k=16))
    assert p0.expert_weight_block_k == 0
    assert (p16.weight_block_k, p16.expert_weight_block_k) == (0, 16)
    vpu, wl = make_vector_chip(), _zwl(batch=16, tp=8, ep=8)
    assert eval_per_op(p16, wl, vpu).compute_us > eval_per_op(p0, wl, vpu).compute_us


def test_hadamard_kv_bf16_flops_and_vector_compute_scaling() -> None:
    """Verify Hadamard KV rotation FLOPs and BF16 vector compute ordering."""
    fn = roofline.compute_hadamard_kv_bf16_flops
    exp_tq = float(2 * 128 * 128 * 5 * 16 * 8)
    assert fn("fp8", (4, 1, 128), 16, 8) == 0.0
    assert fn("turboquant_4bit_nc", (4, 1, 128), 16, 8) == pytest.approx(exp_tq)
    assert fn("int4_per_token_head", (4, 1, 128), 16, 8) == pytest.approx(2.0 * exp_tq)
    chip = make_chip("matmul", fp8_flops_per_s=UNBOUNDED_RATE)
    wl, base = _zwl(batch=2048, tp=8), make_profile()
    kvs = ("fp8", "bf16", "turboquant_4bit_nc", "int4_per_token_head")
    us = {
        kv: eval_per_op(replace(base, kv_dtype=kv), wl, chip).compute_us for kv in kvs
    }
    assert us["int4_per_token_head"] > us["turboquant_4bit_nc"] > us["bf16"] > us["fp8"]
    assert us["int4_per_token_head"] - us["bf16"] == pytest.approx(
        2.0 * (us["turboquant_4bit_nc"] - us["bf16"]), abs=TOL4
    )


@pytest.mark.parametrize("kv_dt", sorted(constants.KV_ONLY_DTYPES))
def test_kv_only_dtypes_allowed_on_kv_and_rejected_elsewhere(kv_dt: str) -> None:
    """Verify KV-only dtypes work for KV and fail everywhere else naming fields."""
    base = make_profile(
        num_layers=4, hidden_size=2048, num_attention_heads=16, num_kv_heads=4
    )
    wl, fin = _dwl(batch=16, tp=8, context=2048), models.finalize_model_profile
    assert fin(replace(base, kv_dtype=kv_dt)).kv_dtype == kv_dt
    assert vmem.validate_advise_inputs(replace(base, weight_dtype="bf16"), wl) is None
    assert kv_dt not in constants.VALID_ACT_DTYPES
    for fld in (
        "weight_dtype",
        "expert_dtype",
        "act_dtype",
        "expert_act_dtype",
        "state_dtype",
    ):
        with pytest.raises(errors.MegakernelConfigError, match=re.escape(fld)):
            fin(replace(base, **{fld: kv_dt}))
    for fld in ("act_dtype", "state_dtype"):
        with pytest.raises(errors.MegakernelConfigError, match=re.escape(fld)):
            models.resolve_model_profile("qwen3.5-397b", **{fld: kv_dt})
    with pytest.raises(errors.MegakernelConfigError, match="act_dtype") as exc:
        models.resolve_model_profile("qwen3.5-397b", act_dtype=kv_dt)
    assert kv_dt not in str(exc.value).split("expected", maxsplit=1)[-1]
    with pytest.raises(errors.MegakernelConfigError, match="act_dtype"):
        make_chip().peak_flops("bf16", kv_dt)
    if kv_dt == "int4_per_token_head":
        pat = r"^Invalid parallelism, layers, or dtype$"
        with pytest.raises(errors.MegakernelConfigError, match=pat):
            vmem.validate_advise_inputs(replace(base, weight_dtype=kv_dt), wl)


def test_hyper_connection_params_vmem_sinkhorn_and_pp_final_mixer() -> None:
    """Verify lowrank HC / mHC params, VMEM/Sinkhorn scaling, and PP final mixer."""
    hc_fn, hc_off = (
        models.hyper_connection_param_count,
        HC("lowrank", 1, lowrank_dim=16),
    )
    off = make_profile(num_layers=2, hidden_size=512, hyper_connection=hc_off)
    assert hc_fn(None, 4, 1024) == 0
    assert hc_fn(hc_off, 4, 1024) == 0
    assert not {"hyper_connection", "mhc"} & set(off.layer_families)

    lr_sp = HC("lowrank", num_streams=4, lowrank_dim=320, has_final_mixer=True)
    lr_b = make_profile(
        "lr-b",
        num_layers=48,
        hidden_size=2560,
        num_attention_heads=24,
        num_kv_heads=2,
        head_dim=256,
        weight_dtype="bf16",
    )
    lr_p = FIN(replace(lr_b, name="lr-hc", layer_families=(), hyper_connection=lr_sp))
    s_b = constants.SUBLAYER_BOUNDARIES_PER_LAYER
    exp_lr = 48 * s_b * (2 * 4 * 2560 * 320 + 16 * 2560) + 2 * 4 * 2560 * 320
    exp_streams = 4
    assert lr_p.residual_streams == exp_streams
    assert "hyper_connection" in lr_p.layer_families
    assert hc_fn(lr_sp, 48, 2560) == exp_lr
    assert (
        compute_decoder_param_count(lr_p) - compute_decoder_param_count(lr_b) == exp_lr
    )
    lr_h = HC("lowrank", num_streams=4, lowrank_dim=16, has_final_mixer=True)
    d_fm = hc_fn(lr_h, 2, 1024, final_mixer_scale=1.0) - hc_fn(
        lr_h, 2, 1024, final_mixer_scale=0.5
    )
    assert d_fm == round(2 * 4 * 1024 * 16 * 0.5)

    m20 = make_profile(
        "mhc20",
        num_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        num_kv_heads=1,
        head_dim=512,
        hyper_connection=HC("mhc", num_streams=4, sinkhorn_iters=20),
    )
    assert "mhc" in m20.layer_families
    assert hc_fn(m20.hyper_connection, 40, 5120) == (
        40 * s_b * (16 + constants.MHC_DYNAMIC_PROJ_TERMS * 4) * 4 * 5120
    )
    m5 = FIN(replace(m20, hyper_connection=HC("mhc", num_streams=4, sinkhorn_iters=5)))
    ms2 = FIN(
        replace(m20, hyper_connection=HC("mhc", num_streams=2, sinkhorn_iters=20))
    )
    wl_m, vpu, hc_t = (
        _zwl(batch=32, tp=8),
        make_vector_chip(),
        roofline.compute_hyper_connection_terms,
    )
    assert hc_t(m20, 40, 8, 32)[2] > hc_t(m5, 40, 8, 32)[2]
    assert hc_t(m20, 40, 8, 32)[2] > hc_t(ms2, 40, 8, 32)[2]
    assert (
        VB(m20, wl_m)["residual_buffer_bytes"] > VB(ms2, wl_m)["residual_buffer_bytes"]
    )
    assert (
        eval_per_op(m20, wl_m, vpu).compute_us > eval_per_op(m5, wl_m, vpu).compute_us
    )

    hc0 = HC("lowrank", num_streams=4, lowrank_dim=64, has_final_mixer=False)
    pp_p = make_profile(
        "hc-p",
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        intermediate_size=8192,
        weight_dtype="bf16",
        kv_dtype="bf16",
        hyper_connection=hc0,
    )
    pp_f = replace(pp_p, hyper_connection=replace(hc0, has_final_mixer=True))
    chip, pp1 = make_chip(), _zwl(batch=4, tp=2, ep=1, pp=1)
    pp2 = replace(pp1, pp=2)
    s0_p, s0_f = EVAL(pp_p, pp2, chip), EVAL(pp_f, pp2, chip)
    assert s0_f == s0_p
    p1, f1 = scope_map(EVAL(pp_p, pp1, chip)), scope_map(EVAL(pp_f, pp1, chip))
    tp_p = roofline.evaluate_pipeline_stage_totals(pp_p, pp2, chip, s0_p)
    tp_f = roofline.evaluate_pipeline_stage_totals(pp_f, pp2, chip, s0_f)
    for sc in ("whole_step", "per_op"):
        delta = f1[sc].step_bound_us - p1[sc].step_bound_us
        e2e_d = tp_f[sc].e2e_bound_us - tp_p[sc].e2e_bound_us
        assert delta > 0.0
        assert e2e_d == pytest.approx(delta, abs=TOL4)


def test_unfinalized_hyper_connection_uses_effective_residual_streams() -> None:
    """Use hyper_connection.num_streams on unfinalized profiles across scopes."""
    hbm = make_hbm_chip()
    unfin = make_profile(
        "unfin-hc",
        finalize=False,
        num_layers=4,
        hidden_size=1024,
        num_attention_heads=8,
        num_kv_heads=4,
        num_attention_layers=4,
        num_moe_layers=0,
        weight_dtype="bf16",
        residual_streams=1,
        hyper_connection=HC("lowrank", 4, lowrank_dim=64),
    )
    fin = FIN(unfin)
    assert (unfin.residual_streams, fin.residual_streams) == (1, 4)
    hc_p = 4 * constants.SUBLAYER_BOUNDARIES_PER_LAYER * (2 * 4 * 1024 * 64 + 16 * 1024)
    bf16_b, fp8_b = float(constants.BF16_BYTES), float(constants.DTYPE_BYTES["fp8"])
    w_b = (4 * 1024 * 2 * (8 * 128 + 4 * 128) + hc_p) * bf16_b
    for batch, tiled in ((16, False), (2048, True)):
        wl = _zwl(batch=batch, tp=1, context=64)
        u_sc, f_sc = scope_map(EVAL(unfin, wl, hbm)), scope_map(EVAL(fin, wl, hbm))
        assert (u_sc["whole_step"].num_vmem_splits > 1) is tiled
        kv_b, tok_r = 4 * batch * 64 * (2 * 4 * 128 * fp8_b), batch * 1024 * bf16_b
        ws_b = (32.0 if tiled else 8.0) * tok_r
        for nm, act_b in (
            ("per_op", 64.0 * tok_r),
            ("single_layer", 32.0 * tok_r),
            ("whole_step", ws_b),
        ):
            assert (u_sc[nm].act_hbm_mb, u_sc[nm].hbm_us) == (
                f_sc[nm].act_hbm_mb,
                f_sc[nm].hbm_us,
            )
            assert u_sc[nm].act_hbm_mb == pytest.approx(
                act_b / 1e6, abs=ROUND_HALF_UNIT_ACT_MB
            )
            exp_us = round(((w_b + kv_b + act_b) / hbm.hbm_bw_bytes_per_s) * 1e6, 2)
            assert u_sc[nm].hbm_us == pytest.approx(exp_us, abs=TOL2)
        if tiled:
            n_sp = u_sc["whole_step"].num_vmem_splits - 1
            cw = round(((64.0 * tok_r - ws_b) / n_sp) / BYTES_PER_GB, 4)
            u_cw, f_cw = (
                u_sc["whole_step"].critical_weight_gb,
                f_sc["whole_step"].critical_weight_gb,
            )
            assert u_cw == f_cw
            assert u_cw == pytest.approx(cw, abs=2.0 * ROUND_HALF_UNIT_WEIGHT_GB)


def test_hf_grouped_o_lora_olora_vmem_and_quant_skip_defaults() -> None:
    """Verify grouped o_lora_rank params/VMEM, quant skips, and serving state dtype."""
    h, nh, nkv, hd, ql, ol, og = 5120, 64, 1, 512, 1280, 1024, 8
    cfg = _txt_cfg(
        "moe",
        model_type="glm_moe_dsa",
        hidden_size=h,
        moe_intermediate_size=2304,
        num_hidden_layers=40,
        num_attention_heads=nh,
        num_key_value_heads=nkv,
        head_dim=hd,
        qk_rope_head_dim=64,
        q_lora_rank=ql,
        o_lora_rank=ol,
        o_groups=og,
        n_routed_experts=384,
        n_shared_experts=1,
        num_experts_per_tok=6,
        hc_mult=4,
        hc_sinkhorn_iters=20,
    )
    cfg["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    p = PARSE(cfg, name="grouped-o-lora")
    assert (p.o_lora_rank, p.o_groups) == (ol, og)
    assert (p.expert_dtype, p.weight_block_k) == ("mxfp4", 32)
    q1, q16 = nh * hd, (nh // 16) * hd
    exp_p1 = float(ql * h + q1 * ql + 2 * nkv * hd * h + ol * q1 + h * og * ol)
    assert ATTN_P(p, 1, 1, 1)[3] == pytest.approx(exp_p1)
    tp16_z = float(ql * h + q16 * ql + 2 * nkv * hd * h + h * ((og * ol) // 16))
    assert (ATTN_P(p, 16, 1, 1)[3] - tp16_z) == pytest.approx(float(ol * q16))

    mla = MP(
        name="mla-ol",
        hidden_size=512,
        num_layers=2,
        num_attention_heads=8,
        num_kv_heads=8,
        head_dim=64,
        intermediate_size=1024,
        kv_lora_rank=128,
        o_lora_rank=64,
    )
    tp4, exp_attn_b, exp_o_delta = WL(tp=4), 1024, 32
    assert VB(mla, tp4)["attn_scratch_bytes"] == exp_attn_b
    ab_o = VB(replace(mla, kv_lora_rank=0), tp4)["attn_scratch_bytes"]
    ab_no = VB(replace(mla, kv_lora_rank=0, o_lora_rank=0), tp4)["attn_scratch_bytes"]
    assert ab_o - ab_no == exp_o_delta

    skip_cfg = load_hf_snapshot_config("qwen3.5-397b")
    st_tc = cast("dict[str, object]", skip_cfg["text_config"])
    st_tc["output_gate_type"] = "sigmoid"
    n_lt = len(cast("list[str]", st_tc["layer_types"]))
    sk_q = [
        f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(3, n_lt, 4)
    ]
    cast("dict[str, object]", skip_cfg["quantization_config"])[
        "modules_to_not_convert"
    ] = sk_q
    sp = PARSE(skip_cfg, name="quant-skip")
    assert (sp.weight_dtype, sp.act_dtype, sp.expert_dtype, sp.expert_act_dtype) == (
        "bf16",
        "bf16",
        "fp8",
        "fp8",
    )
    assert sp.has_attn_output_gate
    ds = models.default_serving_state_dtype
    assert (ds("qwen4_exp_text"), ds("kimi_linear"), ds("qwen3_5_moe_text")) == (
        "fp32",
        "fp32",
        "bf16",
    )
    assert FIN(replace(sp, kv_dtype="bfloat16")).kv_dtype == "bf16"
    assert FIN(replace(sp, kv_dtype="auto")).kv_dtype == "bf16"


def test_turboquant_rejects_unsupported_kv_page_size() -> None:
    """Verify turboquant_4bit_nc accepts page sizes 16 and 64 and rejects 32."""
    assert roofline.turboquant_slot_bytes(128, 16) > 0.0
    assert roofline.turboquant_slot_bytes(128, 64) > 0.0
    pat1 = r"turboquant_4bit_nc requires kv_page_size in \(16, 64\), got 32"
    with pytest.raises(errors.MegakernelConfigError, match=pat1):
        roofline.turboquant_slot_bytes(128, 32)
    prof, chip = make_profile(kv_dtype="turboquant_4bit_nc"), make_chip()
    bad_wl = _dwl(batch=8, tp=8, context=2048, kv_page_size=32)
    pat2 = r"kv_dtype='turboquant_4bit_nc' requires kv_page_size in \(16, 64\)"
    with pytest.raises(errors.MegakernelConfigError, match=pat2):
        advisor.evaluate_scopes(prof, bad_wl, chip)
    for page_size in (16, 64):
        assert advisor.evaluate_scopes(
            prof, replace(bad_wl, kv_page_size=page_size), chip
        )


@pytest.mark.parametrize(
    ("num_kv_heads", "tp_degree", "dcp_degree", "dcp_span", "expected_heads"),
    [
        (4, 8, 4, "tp_group", 2),
        (4, 8, 8, "tp_group", 4),
        (4, 4, 4, "tp_group", 4),
        (4, 8, 2, "tp_group", 1),
        (4, 8, 1, "tp_group", 1),
        (4, 16, 8, "tp_group", 2),
        (4, 16, 16, "tp_group", 4),
        (4, 4, 2, "tp_group", 2),
        (4, 6, 1, "tp_group", 1),
        (4, 6, 2, "tp_group", 2),
        (4, 6, 4, "tp_group", 3),
        (4, 8, 16, "tp_group", 4),
        (0, 8, 4, "tp_group", 0),
        (4, 8, 4, "kv_heads", 2),
        (4, 8, 16, "kv_heads", 4),
        (0, 8, 4, "kv_heads", 0),
        (4, 2, 1, "tp_group", 2),
        (4, 4, 1, "tp_group", 1),
    ],
)
def test_wide_dcp_kv_heads_per_rank_matches_sharding_rule(
    num_kv_heads: int,
    tp_degree: int,
    dcp_degree: int,
    dcp_span: str,
    expected_heads: int,
) -> None:
    """Verify Wide-DCP KV heads per rank across standard and boundary cases."""
    got = vmem.wide_dcp_kv_heads_per_rank(num_kv_heads, tp_degree, dcp_degree, dcp_span)
    assert got == expected_heads


def test_tp_group_wide_dcp_and_kv_heads_attention_params() -> None:
    """Honor explicit kv_split/dcp across VMEM, attn params, and GQA HBM slope."""
    chip = make_chip()
    prof_tp = make_profile(
        "wide-dcp",
        num_layers=16,
        hidden_size=512,
        num_attention_heads=16,
        num_kv_heads=4,
        dcp_span="tp_group",
    )
    wl_s, wl_d = (
        _zwl(batch=4, tp=8, dcp=1, kv_split=4),
        _zwl(batch=4, tp=8, dcp=4, kv_split=1),
    )
    lkv = min(4, math.ceil(4 * 4 / 8))
    exp_ab = 2 * (2 * 2 + 2 * lkv) * 128 + 4 * 2 * 128
    assert VB(prof_tp, wl_s)["attn_scratch_bytes"] == exp_ab
    assert VB(prof_tp, wl_d)["attn_scratch_bytes"] == exp_ab
    lo_wl = _zwl(batch=1, isl=4096, context=4096, tp=8, dcp=1, kv_split=4)
    kv_pt = 16 * (2 * lkv * 128 * float(constants.DTYPE_BYTES["fp8"])) / 4
    exp_delta = ((65536 - 4096) * kv_pt / chip.hbm_bw_bytes_per_s) * 1e6
    hi_wl = replace(lo_wl, isl=65536, context=65536)
    hbm_d = (
        eval_per_op(prof_tp, hi_wl, chip).hbm_us
        - eval_per_op(prof_tp, lo_wl, chip).hbm_us
    )
    assert hbm_d == pytest.approx(exp_delta, abs=TOL2)

    prof_kvh = make_profile(
        "kvh",
        num_layers=4,
        hidden_size=1024,
        num_attention_heads=16,
        num_kv_heads=4,
        dcp_span="kv_heads",
    )
    ekvh = math.ceil(4 / max(1, 8 // min(4, 8)))
    exp_t = (2, ekvh, 256, float(1024 * 2 * (2 * 128 + ekvh * 128)))
    assert ATTN_P(prof_kvh, 8, 1, 4) == exp_t
    assert ATTN_P(replace(prof_kvh, num_kv_heads=0), 8, 1, 4)[1] == 0

    lin = FIN(
        MP(
            name="lin-only",
            num_layers=2,
            num_attention_layers=0,
            num_linear_layers=2,
            num_attention_heads=8,
            num_kv_heads=0,
            head_dim=64,
            hidden_size=512,
            intermediate_size=1024,
            dcp_span="tp_group",
        )
    )
    assert ATTN_P(lin, 4, 1, 1) == (2, 0, 128, 131072.0)
    assert not specs.is_invalid_config_verdict(
        ADV(lin, _dwl(batch=4, tp=8, dcp=2), chip).verdict
    )


def test_mixed_and_decode_dcp_sensitivity_comm_and_dsa_gather() -> None:
    """Verify mixed-phase DCP sensitivity, comm pricing, PCP+DCP, and DSA gather."""
    chip = make_chip()
    prof_ar = make_profile(
        "dcp-ar",
        num_layers=4,
        hidden_size=1024,
        num_attention_heads=16,
        num_kv_heads=4,
        weight_dtype="bf16",
    )
    prof_no_ar = replace(prof_ar, name="dcp-no-ar", ar_slots_per_layer=0)

    def _sens(prof: MP, phase: advisor.Phase, dcp: int) -> dict[str, float]:
        """Return unresolved assumption sensitivities keyed by name."""
        wl = (
            _zwl("decode", batch=2, tp=8, dcp=dcp, isl=1, context=128)
            if phase == "decode"
            else _zwl("mixed", batch=1, tp=8, dcp=dcp, isl=1, chunk_size=1, context=128)
        )
        return {
            str(e["name"]): float(str(e["sensitivity_us"]))
            for e in ADV(prof, wl, chip).unresolved_assumptions
        }

    exp_hops = 4 * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * round(math.log2(4))
    lo_us, hi_us = chip.collective_latency_us_bracket
    ar = {(ph, d): _sens(prof_ar, ph, d) for ph in ("decode", "mixed") for d in (1, 4)}
    tol3, cf = 3.0 * ROUND_HALF_UNIT_US, constants.PER_OP_COLLECTIVE_CALL_FACTOR
    for key, exp in (
        ("collective_latency_us", round(exp_hops * (hi_us - lo_us), 2)),
        ("per_op_collective_call_factor", round((cf - 1.0) * exp_hops * hi_us, 2)),
    ):
        delta = ar[("mixed", 4)][key] - ar[("mixed", 1)][key]
        dec_d = ar[("decode", 4)][key] - ar[("decode", 1)][key]
        assert delta > 0.0
        assert delta == pytest.approx(dec_d, abs=TOL4)
        assert delta == pytest.approx(exp, abs=tol3)

    bs_k = "boundary_sync_hop_factor"
    bd_d = _sens(prof_no_ar, "decode", 4)[bs_k] - _sens(prof_no_ar, "decode", 1)[bs_k]
    bd_m = _sens(prof_no_ar, "mixed", 4)[bs_k] - _sens(prof_no_ar, "mixed", 1)[bs_k]
    assert bd_m > 0.0
    assert bd_m == pytest.approx(bd_d, abs=TOL4)
    exp_bd = round(
        constants.BOUNDARY_SYNC_HOP_FACTOR * chip.collective_latency_s * 1e6, 2
    )
    assert bd_m == pytest.approx(exp_bd, abs=tol3)

    def _comm(phase: advisor.Phase, b: int, ch: int, d: int) -> float:
        """Return per_op comm latency in us for DCP comm delta check."""
        return eval_per_op(
            prof_ar,
            _zwl(phase, batch=b, tp=8, dcp=d, isl=1, chunk_size=ch, context=128),
            chip,
        ).comm_us

    bf16_b, fp32_b = float(constants.BF16_BYTES), float(constants.FP32_BYTES)
    per_head = bf16_b * 128 + fp32_b * (128 + constants.LSE_SCALARS_PER_HEAD)
    eg_bw = chip.ici_egress_bw_bytes_per_s
    exp_comm = (
        (4 * 3 * 2 * 2 * per_head) / eg_bw + exp_hops * chip.collective_latency_s
    ) * 1e6
    mc_d, dc_d = (
        _comm("mixed", 1, 1, 4) - _comm("mixed", 1, 1, 1),
        _comm("decode", 2, 0, 4) - _comm("decode", 2, 0, 1),
    )
    assert mc_d > 0.0
    assert mc_d == pytest.approx(dc_d, abs=TOL2)
    assert mc_d == pytest.approx(exp_comm, abs=TOL2)

    pcp_gqa = make_profile("pcp-gqa", intermediate_size=14336, weight_dtype="bf16")
    pcp1 = make_workload(
        "mixed", batch=4, isl=4096, chunk_size=1024, tp=4, kv_split=2, dcp=1, pcp=2
    )
    pcp_d = (
        eval_per_op(pcp_gqa, replace(pcp1, dcp=2), chip).comm_us
        - eval_per_op(pcp_gqa, pcp1, chip).comm_us
    )
    pcp_lat = (
        8 * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * chip.collective_latency_s * 1e6
    )
    assert (pcp_d - pcp_lat) == pytest.approx(
        (8 * 4 * 8 * per_head) / eg_bw * 1e6, abs=TOL2 + 1e-4
    )

    d1 = {"num_kv_heads": 1, "intermediate_size": 14336, "kv_lora_rank": 512}
    d2 = {"qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "index_topk": 512}
    d3 = {"index_head_dim": 128, "index_n_heads": 32, "num_indexer_layers": 8}
    dsa = make_profile("dsa-mix", **d1, **d2, **d3, weight_dtype="bf16")
    ctx_d = _build_scope_context(dsa, replace(pcp1, dcp=2), chip)
    rcap = constants.INDEXER_RADIX_PASSES * constants.INDEXER_RADIX_BUCKETS
    assert ctx_d.dcp_query_all_gather_transfer_s == pytest.approx(
        (8 * 4 * 8 * (512 + 64) * bf16_b) / eg_bw
    )
    exp_post = 8 * 4 * 8 * (512 * bf16_b + fp32_b) + 8 * 4 * min(512, rcap) * fp32_b
    assert ctx_d.dcp_post_attn_transfer_s == pytest.approx(exp_post / eg_bw)


def test_expert_block_k_mxfp4_dense_block_and_override_cascades() -> None:
    """Verify MXFP4 expert_weight_block_k HBM delta and act/expert/weight cascades."""
    m4k, d_b = constants.MXFP4_BLOCK_K, constants.DTYPE_BYTES
    m4_q = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "expert_dtype": "fp4",
        "scale_fmt": "ue8m0",
        "expert_weight_block_k": m4k,
    }
    parsed = _pq(m4_q, "mxfp4-128", layers=8, experts=16)
    assert (
        parsed.weight_block_k,
        parsed.expert_weight_block_k,
        parsed.expert_dtype,
    ) == (128, m4k, "mxfp4")
    chip, wl = make_chip(), _dwl(batch=1, tp=1, ep=1, context=1024)
    fp4 = FIN(replace(parsed, expert_dtype="fp4"))
    exp_gb = (8 * 16 * 3 * 2048 * 2048 * (d_b["fp4"] - d_b["mxfp4"])) / BYTES_PER_GB
    hbm_d = ADV(fp4, wl, chip).hbm_used_gb - ADV(parsed, wl, chip).hbm_used_gb
    assert hbm_d == pytest.approx(exp_gb, abs=10.0 ** (-verdict.ROUND_GB_DECIMALS))

    dyn_q = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "modules_to_not_convert": ["model.layers.*.self_attn.q_proj"],
    }
    dyn = _pq(dyn_q, "dyn-moe", layers=4, experts=2)
    assert dyn.expert_act_dtype == "fp8"
    fp8_b = replace(dyn, act_dtype="fp8", kv_dtype="bf16")
    act_bf16 = RES(fp8_b, act_dtype="bf16")
    assert (act_bf16.act_dtype, act_bf16.expert_act_dtype) == ("bf16", "")
    mxu, pf_wl = make_chip("matmul"), _zwl("prefill", batch=1, isl=1024, tp=1, ep=1)
    exp_us = (
        (2.0 * 1024 * 4 * 2 * 3 * 2048 * 2048)
        * (1.0 / chip.bf16_flops_per_s - 1.0 / chip.fp8_flops_per_s)
        * 1e6
    )
    cmp_d = (
        eval_per_op(act_bf16, pf_wl, mxu).compute_us
        - eval_per_op(fp8_b, pf_wl, mxu).compute_us
    )
    assert cmp_d == pytest.approx(exp_us, abs=TOL2)
    base_us = eval_per_op(dyn, WL(), "tpu7x").compute_us
    for kw, exp_ea in (
        ({"expert_dtype": "bf16"}, ""),
        ({"expert_dtype": "mxfp4"}, "fp8"),
        ({"expert_dtype": "fp8"}, "fp8"),
        ({"kv_dtype": "bf16"}, "fp8"),
    ):
        assert RES(dyn, **kw).expert_act_dtype == exp_ea
    assert (
        eval_per_op(RES(dyn, expert_dtype="fp8"), WL(), "tpu7x").compute_us == base_us
    )
    assert (
        RES(replace(dyn, weight_dtype="fp8"), weight_dtype="bf16").expert_act_dtype
        == ""
    )

    h1 = {"hidden_size": 2048, "num_attention_heads": 16, "num_kv_heads": 4}
    h2 = {"intermediate_size": 8192, "num_experts": 16, "top_k": 2}
    h3 = {"moe_intermediate_size": 1024, "num_moe_layers": 8, "weight_dtype": "bf16"}
    h4_d = {"expert_dtype": "fp8", "act_dtype": "bf16", "expert_act_dtype": "fp8"}
    hyb = make_profile("hyb", **h1, **h2, **h3, **h4_d)
    assert RES(hyb, act_dtype="bf16").expert_act_dtype == "fp8"
    assert RES(hyb, act_dtype="bf16", kv_dtype="int8").expert_act_dtype == "fp8"
    wu_cascade = RES(replace(hyb, state_dtype="bf16"), weight_dtype="fp8")
    assert (wu_cascade.weight_dtype, wu_cascade.act_dtype, wu_cascade.expert_dtype) == (
        "fp8",
        "fp8",
        "fp8",
    )
    assert (wu_cascade.expert_act_dtype, wu_cascade.dtype_source) == (
        "",
        "flag (weight_dtype, act_dtype, expert_act_dtype)",
    )
    wu = RES(replace(hyb, state_dtype="bf16"), weight_dtype="fp8", act_dtype="bf16")
    assert (wu.weight_dtype, wu.act_dtype, wu.expert_dtype) == ("fp8", "bf16", "fp8")
    assert (wu.expert_act_dtype, wu.dtype_source) == ("fp8", "flag (weight_dtype)")
    for fld, val in (("kv_dtype", "int8"), ("state_dtype", "fp16")):
        upd = RES(hyb, **{fld: val})
        assert (getattr(upd, fld), upd.dtype_source) == (val, f"flag ({fld})")


def test_expert_act_preservation_with_int_quant_and_canonical_block_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hybrid int4/int8 expert_act preservation and canonical block_k."""
    q_h = {"num_experts": 16, "top_k": 2, "moe_intermediate_size": 1024}
    q_d = {"weight_dtype": "bf16", "expert_dtype": "int4", "act_dtype": "bf16"}
    h4 = make_profile(**q_h, **q_d, expert_act_dtype="fp8")
    rp = models.resolve_precision
    assert rp(h4, {"kv_dtype": "bf16"}).expert_act_dtype == "fp8"
    h4_b = replace(h4, expert_dtype="bf16")
    assert (
        rp(h4_b, {"expert_dtype": "bf16", "kv_dtype": "bf16"}).expert_act_dtype == "fp8"
    )
    h_fp8, cbk = (
        replace(h4, expert_dtype="fp8"),
        models.CANONICAL_EXPERT_BLOCK_K_BY_DTYPE,
    )
    monkeypatch.setattr(
        models,
        "SUPPORTED_EXPERT_OVERRIDE_DTYPES",
        models.SUPPORTED_EXPERT_OVERRIDE_DTYPES | constants.INT_QUANT_DTYPES,
    )
    monkeypatch.setattr(
        models,
        "CANONICAL_EXPERT_BLOCK_K_BY_DTYPE",
        MappingProxyType({**cbk, "int4": 0, "int8": 0}),
    )
    for ov, exp in (
        ({"expert_dtype": "int4"}, "fp8"),
        ({"expert_dtype": "int8"}, "fp8"),
        ({"expert_dtype": "bf16"}, ""),
        ({"act_dtype": "fp8"}, ""),
    ):
        assert rp(h_fp8, cast("models.DtypeOverrides", ov)).expert_act_dtype == exp
    assert models.SUPPORTED_EXPERT_OVERRIDE_DTYPES.issubset(
        models.CANONICAL_EXPERT_BLOCK_K_BY_DTYPE
    )
    cur_cbk = models.CANONICAL_EXPERT_BLOCK_K_BY_DTYPE
    monkeypatch.setattr(
        models,
        "CANONICAL_EXPERT_BLOCK_K_BY_DTYPE",
        MappingProxyType({k: v for k, v in cur_cbk.items() if k != "fp8"}),
    )
    with pytest.raises(U_ERR, match="missing canonical block_k entry"):
        RES("kimi-k3", expert_dtype="fp8")


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [pytest.param(f, v, id=cid) for f, v, cid in hf_scalar_int_invalid_cases()],
)
def test_new_hf_scalar_int_fields_reject_invalid(
    field_name: str, invalid_value: object
) -> None:
    """Verify new HF scalar int fields reject bools, floats, and out-of-range ints."""
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match=re.escape(field_name.removeprefix("text_")),
    ):
        models.parse_hf_config_profile(
            build_scalar_int_hf_config(field_name, invalid_value), name="bad-scalar-int"
        )


@pytest.mark.parametrize("field_name", HF_SCALAR_INT_ZERO_FIELDS)
def test_new_hf_scalar_int_zero_allowed_fields_preserve_zero(field_name: str) -> None:
    """Verify explicit zero is accepted for zero-allowed HF scalar int fields."""
    prof = models.parse_hf_config_profile(
        build_scalar_int_hf_config(field_name, 0), name=f"zero-{field_name}"
    )
    assert (prof.expert_weight_block_k, prof.weight_block_k) == (
        0 if field_name == "expert_weight_block_k" else None,
        0,
    )


def test_hyper_connection_spec_validation() -> None:
    """Verify HyperConnectionSpec and preset HC parsing fail closed on invalid specs."""
    cases: tuple[tuple[Callable[[], object], str], ...] = (
        (
            lambda: HC(kind=cast("constants.HyperConnectionKind", "invalid")),
            r"HyperConnectionSpec\.kind must be one of",
        ),
        (lambda: HC(kind="mhc", num_streams=0), "num_streams must be >= 1"),
        (lambda: HC(kind="lowrank", num_streams=4, lowrank_dim=0), "lowrank_dim"),
        (lambda: HC(kind="mhc", num_streams=4, sinkhorn_iters=0), "sinkhorn_iters"),
        (
            lambda: models.parse_preset_hyper_connection(
                {"kind": "mhc", "num_streams": 4, "sinkhorn_iters": 10, "extra": 1}
            ),
            "Unknown hyper_connection",
        ),
    )
    for fn, pat in cases:
        with pytest.raises(C_ERR, match=pat):
            fn()


def test_preset_parsers_reject_invalid_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify preset JSON parsing rejects bad hyper_connection or bad dcp_span."""
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    base = {
        "num_layers": 4,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 128,
        "dtype_basis": "config",
    }
    for fld, ov in (
        ("hyper_connection", {"hyper_connection": "lowrank"}),
        ("kind", {"hyper_connection": {}}),
        ("dcp_span", {"dcp_span": "bad_span"}),
    ):
        (tmp_path / "models.json").write_text(
            json.dumps({"presets": {"bad": {**base, **ov}}, "aliases": {}}),
            encoding="utf-8",
        )
        with pytest.raises(C_ERR, match=re.escape(fld)):
            models.load_model_presets()


def _txt_cfg(kind: Literal["dense", "moe"], **tc_kw: object) -> dict[str, object]:
    """Return HF config with `text_config` updated from `tc_kw`."""
    cfg = make_hf_config(kind, num_layers=4, num_experts=8)
    cast("dict[str, object]", cfg["text_config"]).update(tc_kw)
    return cfg


def test_hf_moe_freq_and_hc_validation() -> None:
    """Verify HF moe_layer_freq and partial/None hyper-connection rejection."""
    for freq, extra, exp in (
        ([False, True, True, True], {}, 3),
        (1, {"first_k_dense_replace": 1}, 3),
    ):
        got = PARSE(_txt_cfg("moe", moe_layer_freq=freq, **extra), name="f")
        assert got.num_moe_layers == exp
    bad_fs = (2, 0, True, [1, 0], *([0, x, 1, 1] for x in ("bad", 1.5, -1, None)))
    for bf in bad_fs:
        with pytest.raises(U_ERR, match="moe_layer_freq"):
            PARSE(_txt_cfg("moe", moe_layer_freq=bf), name="bad-f")
    for k in ("hc_count", "hc_lowrank", "hc_mult", "hc_sinkhorn_iters"):
        for val in (4, None):
            with pytest.raises(U_ERR):
                PARSE(_txt_cfg("dense", **{k: val}), name="bad-hc")
    for bad_hc in (
        {"hc_count": 4, "hc_lowrank": 32, "hc_mult": 2},
        {"hc_mult": 4, "hc_sinkhorn_iters": 10, "hc_lowrank": 16},
        {"hc_count": 4, "hc_lowrank": 0},
        {"hc_mult": 4, "hc_sinkhorn_iters": 0},
    ):
        with pytest.raises(U_ERR):
            PARSE(_txt_cfg("dense", **bad_hc), name="bad-hc-mix")
    for disabled_hc in (
        {"hc_count": 1, "hc_lowrank": 0},
        {"hc_mult": 1, "hc_sinkhorn_iters": 0},
    ):
        assert (
            PARSE(_txt_cfg("dense", **disabled_hc), name="no-hc").hyper_connection
            is None
        )


def test_hf_gate_scalar_and_mlp_only_edge_cases(tmp_path: Path) -> None:
    """Verify HF gate flags, int scalars, mlp_only_layers, and NaN rejection."""
    for gv, flag in (("sigmoid", True), ("swish", True), ("none", False)):
        p_g = PARSE(_txt_cfg("dense", output_gate_type=gv), name="g")
        assert p_g.has_attn_output_gate is flag
    for bg in ("bogus_gate", 123, True):
        with pytest.raises(U_ERR):
            PARSE(_txt_cfg("dense", output_gate_type=bg), name="bad-g")
    p_ag = PARSE(_txt_cfg("dense", attention_output_gate=True), name="ag")
    assert p_ag.has_attn_output_gate
    for bad_ag in ("yes", "true"):
        with pytest.raises(U_ERR, match="attention_output_gate"):
            PARSE(_txt_cfg("dense", attention_output_gate=bad_ag), name="bad-ag")
    exp_scalar_layers = 4
    for raw_l in (4.0, "4"):
        p_sc = PARSE(_txt_cfg("dense", num_hidden_layers=raw_l), name="s")
        assert p_sc.num_layers == exp_scalar_layers
    bad_ts = (
        {"dtype": 123},
        {"layer_types": [123, "full_attention", "full_attention", "full_attention"]},
        {"mlp_only_layers": "0"},
    )
    for bt in bad_ts:
        with pytest.raises(U_ERR):
            PARSE(_txt_cfg("moe", **bt), name="bad-txt")
    with pytest.raises(U_ERR, match="act_dtype"):
        _pq({"quant_method": "fp8", "act_dtype": 123}, "ba", kind="dense", layers=2)
    for mlp_only, exp_moe in (([0, 1], 2), ([], 4)):
        p_m = PARSE(_txt_cfg("moe", mlp_only_layers=mlp_only), name="mlp")
        assert p_m.num_moe_layers == exp_moe
    nan_path = tmp_path / "nan.json"
    nan_path.write_text('{"hidden_size": NaN}', encoding="utf-8")
    with pytest.raises(C_ERR):
        RES(nan_path)


def test_mxfp8_nvfp4_compressed_tensors_and_fp8_quant_skip() -> None:
    """Verify MXFP8/NVFP4, compressed-tensors sub-byte block_k, and FP8 skip."""
    m8_k, bk_64, bk_32 = constants.MXFP8_BLOCK_K, 64, 32
    assert (
        _pq({"quant_method": "mxfp8"}, "m8", layers=8, experts=16).weight_block_k
        == m8_k
    )
    p_al = _pq(
        {"quant_method": "mxfp8", "block_size": [1, 32]}, "ma", layers=8, experts=16
    )
    assert (p_al.weight_dtype, p_al.expert_dtype) == ("fp8", "fp8")
    assert (p_al.weight_block_k, p_al.expert_weight_block_k) == (m8_k, None)
    hyb = PARSE(_mxfp8_cfg(), name="mxfp8-nvfp4")
    assert (hyb.weight_dtype, hyb.expert_dtype) == ("fp8", "nvfp4")
    assert (hyb.weight_block_k, hyb.expert_weight_block_k) == (
        m8_k,
        constants.NVFP4_BLOCK_K,
    )
    exp_bk = _mxfp8_cfg()
    cast("dict[str, object]", exp_bk["quantization_config"])["weight_block_k"] = bk_64
    assert PARSE(exp_bk, name="explicit-bk").weight_block_k == bk_64

    ct = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    p_ct = _pq(
        {
            **ct,
            "ignored_layers": ["model.layers.*.self_attn.*"],
            "config_groups": {"g0": {"weights": {"num_bits": 4, "group_size": bk_32}}},
        },
        "ct-sk",
    )
    assert (p_ct.weight_dtype, p_ct.expert_dtype) == ("bf16", "mxfp4")
    assert (p_ct.weight_block_k, p_ct.expert_weight_block_k) == (0, bk_32)
    g64 = {"g0": {"weights": {"num_bits": 4, "group_size": bk_64}}}
    assert _pq({**ct, "config_groups": g64}, "ct-64").weight_block_k == bk_64
    g_no = {"g0": {"weights": {"num_bits": 4}}}
    assert _pq({**ct, "config_groups": g_no}, "ct-32").weight_block_k == bk_32
    nv4_q = {"quant_method": "fp8", "weight_dtype": "nvfp4", "expert_dtype": "nvfp4"}
    assert _pq(nv4_q, "nv4", kind="dense", layers=2).weight_dtype == "nvfp4"
    assert {"fp4", "mxfp4", "nvfp4"} == set(constants.FP4_WEIGHT_DTYPES)

    projs = ("q_proj", "k_proj", "v_proj", "o_proj")
    skip_a = [f"model.layers.{i}.self_attn.{p}" for i in range(4) for p in projs]
    base_sk = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": skip_a,
    }
    p_f = _pq(base_sk, "fp8-sk", experts=16)
    assert (p_f.weight_dtype, p_f.expert_dtype) == ("bf16", "fp8")
    assert (p_f.weight_block_k, p_f.expert_weight_block_k) == (0, 128)
    p_fe = _pq({**base_sk, "expert_weight_block_k": 64}, "fp8-ske", experts=16)
    assert (p_fe.weight_block_k, p_fe.expert_weight_block_k) == (0, 64)

    re_cfg = _mxfp8_cfg()
    re_q = cast("dict[str, object]", re_cfg["quantization_config"])
    re_q["ignored_layers"] = [r"re:.*\.self_attn\.q_proj$"]
    p_re = PARSE(re_cfg, name="m8-re")
    assert (p_re.weight_dtype, p_re.expert_dtype) == ("bf16", "nvfp4")
    for bad_bs in ([], [True, 128], [128, -1]):
        with pytest.raises(U_ERR):
            _pq({"quant_method": "fp8", "weight_block_size": bad_bs}, "bad-wbs")


def test_mxfp8_and_nvfp4_quant_rejections() -> None:
    """Verify MXFP8 and NVFP4 validation fails closed with specific diagnostics."""
    wb, fmt = r"weight_block_size=\[1, 32\]", "Unsupported mxfp8 moe_quant_format"
    algo, nvf = "Unsupported mxfp8 moe_quant_algo", "nvfp4-pack-quantized"
    m8, n4, ov = "mxfp8", "nvfp4", "only valid with quant_method"

    def _chk(
        match: str, mode: str = "u", sec: str = "q", pops: str = "", **upd: object
    ) -> None:
        """Mutate or replace one section of `_mxfp8_cfg()` and assert failure."""
        key, cfg = (
            ("quantization_config" if sec == "q" else "text_config"),
            _mxfp8_cfg(),
        )
        if mode == "r":
            cfg[key] = dict(upd)
        else:
            sub = cast("dict[str, object]", cfg[key])
            for k in pops.split():
                sub.pop(k, None)
            sub.update(upd)
        with pytest.raises(U_ERR, match=match):
            PARSE(cfg, name=f"bad-{key}")

    _chk(wb, "r", quant_method=m8, weight_block_size=[1, 16])
    _chk(wb, "r", quant_method=m8, weight_block_size=[128, 128])
    _chk("non-empty sequence", "r", quant_method=m8, block_size=32)
    _chk(wb, "r", quant_method=m8, weight_block_k=32, block_size=32)
    for bad_al in ("AWQ", ""):
        _chk(algo, moe_quant_algo=bad_al)
    _chk("moe_quant_algo must be a string", moe_quant_algo=123)
    for gs in (0, -16):
        _chk("group_size must be >= 1", group_size=gs)
    _chk("requires group_size=16, got 32", group_size=32)
    _chk("requires positive group_size", pops="group_size")
    _chk("requires expert_weight_block_k=16, got 32", expert_weight_block_k=32)
    _chk("expert_weight_block_k must be >= 0", expert_weight_block_k=-16)
    _chk("expert_weight_block_k must be >= 0, got None", expert_weight_block_k=None)
    for bad_fmt in ("bogus", "", None, 123):
        _chk(fmt, moe_quant_format=bad_fmt)
    _chk(
        "only valid for nvfp4",
        pops="moe_quant_algo moe_quant_format",
        expert_dtype="fp8",
    )
    _chk(
        "requires nvfp4",
        pops="moe_quant_algo group_size",
        moe_quant_format=nvf,
        expert_dtype="fp8",
    )
    _chk(ov, "r", quant_method="fp8", weight_block_size=[1, 128], moe_quant_algo=n4)
    _chk(ov, "r", quant_method="fp8", weight_block_size=[1, 128], moe_quant_format=nvf)
    _chk("Conflicting expert_dtype", expert_dtype="fp8")
    _chk("Conflicting expert_dtype", sec="t", expert_dtype="fp8")


def test_expert_weight_block_k_none_inherits_zero_disables() -> None:
    """Verify omitted expert_weight_block_k inherits dense block_k while 0 disables."""
    bk, fp8_b = 128, constants.DTYPE_BYTES["fp8"]
    base = make_profile(
        "moe-bk",
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        intermediate_size=4096,
        num_experts=64,
        top_k=4,
        moe_intermediate_size=1024,
        weight_block_k=bk,
    )
    zero_e = FIN(replace(base, expert_weight_block_k=0))
    unblk = FIN(replace(base, weight_block_k=0, expert_weight_block_k=0))
    vpu, wl = make_vector_chip(), _zwl(batch=8, tp=8, ep=8)
    inh_us, z_us, u_us = (
        eval_per_op(p, wl, vpu).compute_us for p in (base, zero_e, unblk)
    )
    d_el = float(base.num_layers) * ATTN_P(base, wl.tp, 1)[3]
    vr, us_s = vpu.vector_f32_ops_per_s, verdict.MICROSECONDS_PER_SECOND
    vops = constants.SUBCHANNEL_VPU_OPS_PER_BLOCK * wl.batch * d_el
    exp_d = DEQ(DQ_SP(d_el, bk, fp8_b), vops, vr, strict=False) * us_s
    assert z_us - u_us == pytest.approx(exp_d, abs=TOL2)

    eloc, r_k = base.num_experts // wl.ep, base.top_k / base.num_experts
    ehit = max(1.0, eloc * (1.0 - (1.0 - min(1.0, r_k)) ** wl.batch))
    rp = 3 * base.moe_intermediate_size * base.hidden_size
    m_flops = (
        2.0 * base.num_layers * wl.batch * base.top_k * rp * eloc / base.num_experts
    )
    m_spec = DQ_SP(float(base.num_layers) * ehit * rp, bk, fp8_b)
    assert inh_us - z_us == pytest.approx(
        DEQ(m_spec, m_flops, vr, strict=False) * us_s, abs=TOL2
    )

    qhf = load_hf_snapshot_config("qwen3.5-397b")
    assert PARSE(qhf, name="q-om").expert_weight_block_k is None
    cast("dict[str, object]", qhf["quantization_config"])["expert_weight_block_k"] = 0
    assert PARSE(qhf, name="q-z").expert_weight_block_k == 0


def test_tp_group_hadamard_and_core_legality_act_checks() -> None:
    """Verify tp_group Hadamard FLOPs invariance under DCP and core act checks."""
    base = make_profile(
        intermediate_size=14336,
        dcp_span="tp_group",
        weight_dtype="bf16",
        act_dtype="bf16",
        kv_dtype="bf16",
    )
    mxu = make_chip("matmul")
    for qkv in ("turboquant_4bit_nc", "int4_per_token_head"):
        qp = replace(base, kv_dtype=qkv)
        w1 = _zwl(batch=512, isl=4096, context=8192, tp=8, dcp=1, kv_split=1)
        w4 = _zwl(batch=512, isl=4096, context=8192, tp=8, dcp=4, kv_split=4)
        d1 = eval_per_op(qp, w1, mxu).compute_us - eval_per_op(base, w1, mxu).compute_us
        d4 = eval_per_op(qp, w4, mxu).compute_us - eval_per_op(base, w4, mxu).compute_us
        min_delta_us = 0.5
        assert d4 == pytest.approx(d1, abs=TOL2)
        assert d1 > min_delta_us

    chip, qwen = make_chip(), RES("qwen3.5-397b")
    for kv_dt in sorted(constants.KV_ONLY_DTYPES):
        tqp = models.resolve_precision(qwen, {"kv_dtype": kv_dt})
        ctx_k = _build_scope_context(tqp, _dwl(batch=8, tp=8, ep=8), chip)
        assert ctx_k.peak_attn == pytest.approx(chip.peak_flops("bf16", tqp.act_dtype))
    wl = _dwl(batch=8, tp=8, ep=1)
    ctx = _build_scope_context(base, wl, chip)
    leg = vmem.CoreLegalityContext(
        ctx.active_tokens, ctx.eff_tp, ctx.ep_dp, ctx.plan_error
    )
    ev_leg = vmem.evaluate_core_legality
    for ok_a in ("fp8", "bf16"):
        assert (
            "dtype_not_in_core"
            not in ev_leg("whole_step", replace(base, act_dtype=ok_a), wl, chip, leg)[1]
        )
    for bad_a in ("fp32", "fp16"):
        st, blk = ev_leg("whole_step", replace(base, act_dtype=bad_a), wl, chip, leg)
        assert st == "outside_core_limits"
        assert "dtype_not_in_core" in blk


def test_kv_core_readiness_rejects_bad_head_dim_and_mla() -> None:
    """Reject non-power-of-2 / small TurboQuant head_dim and MLA KV-only dtypes."""
    tq, i4 = "turboquant_4bit_nc", "int4_per_token_head"
    uh, pm = "unsupported_kv_head_dim", "power-of-two head_dim"
    um, dm = "unsupported_mla_kv_dtype", "does not support MLA"
    wl, chip = _dwl(batch=4, tp=2, context=1024), make_chip()
    for kv_dt, hd, lora, reason, pat in (
        (tq, 64, 0, uh, pm),
        (tq, 192, 0, uh, pm),
        (tq, 128, 512, um, dm),
        (i4, 128, 512, um, dm),
    ):
        prof = make_profile(
            num_layers=4,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=hd,
            kv_dtype=kv_dt,
            kv_lora_rank=lora,
        )
        reasons, hard = vmem.collect_validation_reasons(prof, wl)
        assert hard
        assert reason in reasons
        with pytest.raises(C_ERR, match=pat):
            EVAL(prof, wl, chip)


def test_quant_sweep_spec_tokens_dcp_mesh_and_mxfp4_hf() -> None:
    """Verify sweep spec_tokens/dedup, DCP mesh validation, and MXFP4 HF parsing."""
    stok, rso = 7, advisor.RegimeSweepOptions
    s7 = advisor.advise_regimes(
        "qwen3.5-397b", "tpu7x", options=rso(base_workload=WL(spec_tokens=stok))
    )
    assert any(e.phase == "mixed" for e in s7.regimes)
    for e in s7.regimes:
        if e.phase in ("decode", "prefill"):
            assert e.workload["spec_tokens"] == 0
        elif e.phase == "mixed" or not e.label.startswith("Spec Verify Saturated"):
            assert e.workload["spec_tokens"] == stok

    sk = advisor.advise_regimes(
        "kimi-k3", "tpu7x", options=rso(base_workload=WL(objective="throughput"))
    )
    kv = [
        e
        for e in sk.regimes
        if e.phase == "verify" and not e.label.startswith("Spec Verify Saturated")
    ]
    assert kv
    assert all(e.workload["spec_tokens"] == stok for e in kv)

    dp8 = advisor.advise_regimes(
        "qwen3.5-397b", "tpu7x", options=rso(tp=8, ep=8, dp=8, deployment_preset=False)
    )
    batch_b8 = 8
    assert (
        sum(
            1
            for e in dp8.regimes
            if e.phase == "verify" and e.workload["batch"] == batch_b8
        )
        == 1
    )

    kimi, chip = RES("kimi-k3"), make_chip()
    pf_dcp = make_workload("prefill", batch=1, isl=1024, tp=1, ep=1, dcp=4)
    assert not vmem.collect_validation_reasons(kimi, pf_dcp, chip)[1]
    vmem.validate_advise_inputs(kimi, pf_dcp, chip)

    bad_dcp = _dwl(batch=4, context=1024, tp=2, ep=2, dcp=4)
    r_dc, h_dc = vmem.collect_validation_reasons(kimi, bad_dcp, chip)
    assert h_dc
    assert "dcp_not_dividing_tp" in r_dc
    with pytest.raises(C_ERR, match="dcp_not_dividing_tp"):
        vmem.validate_advise_inputs(kimi, bad_dcp, chip)

    m4k = constants.MXFP4_BLOCK_K
    m4_q = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "expert_dtype": "fp4",
        "scale_fmt": "ue8m0",
        "weight_block_size": [m4k, m4k],
    }
    pm = _pq(m4_q, "mxfp4-exp", layers=8, experts=16)
    assert (pm.weight_dtype, pm.expert_dtype) == ("fp8", "mxfp4")
    assert (pm.weight_block_k, pm.expert_weight_block_k) == (m4k, m4k)


def test_binding_unit_priors_dtype_aliases_and_vmem_mesh_gaps() -> None:
    """Verify binding units, priors, dtype aliases, MLA q_lora=0, and VMEM mesh."""
    prof, bwl = make_profile(hidden_size=512, num_layers=2), _dwl(batch=1, tp=1, ep=1)
    h_wl = replace(bwl, host_head_per_op_us=500.0, op_overhead_us=1.0)
    l_wl = replace(bwl, host_head_per_op_us=50.0, op_overhead_us=100.0)
    assert eval_per_op(prof, h_wl, "tpu7x").binding_unit == "host"
    assert eval_per_op(prof, l_wl, "tpu7x").binding_unit == "launch"
    slow_ici = make_chip(
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_link_bw_bytes_per_s=1e6,
        ici_egress_bw_bytes_per_s=1e6,
    )
    rep_lg = ADV(RES("glm-5.2"), replace(bwl, dcp=4, context=4096), slow_ici)
    assert scope_map(rep_lg)["layer_group"].binding_unit == "comm"

    q35, t7 = RES("qwen3.5-397b"), make_chip()
    meas = specs.load_measurements("bundled", chip_name="tpu7x")
    ectx, *_ = _prepare_scope_evaluation(
        q35, _dwl(batch=16, tp=8, ep=8), t7, measurements=meas
    )
    assert ectx.launch_gap_upper_us == pytest.approx(1.5)
    assert t7.peak_flops("bf16", "bfloat16") == t7.bf16_flops_per_s
    assert t7.peak_flops("fp8", "float16") == t7.bf16_flops_per_s
    exp_fp32 = constants.FP32_TO_BF16_FLOPS_RATIO * t7.bf16_flops_per_s
    assert t7.peak_flops("bf16", "float32") == pytest.approx(exp_fp32)
    for bkw in (
        {"act_dtype": "bogus"},
        {"expert_act_dtype": "bogus"},
        {"weight_block_k": -1},
        {"expert_weight_block_k": -1},
        {"dcp_span": "bad"},
    ):
        with pytest.raises(C_ERR):
            FIN(replace(q35, **bkw))

    m1 = {"hidden_size": 512, "num_layers": 2, "num_attention_heads": 8}
    m2 = {"num_kv_heads": 1, "head_dim": 64, "intermediate_size": 1024}
    m3 = {"kv_lora_rank": 128, "q_lora_rank": 0, "qk_nope_head_dim": 64}
    mla0 = FIN(MP(name="mla0", **m1, **m2, **m3, qk_rope_head_dim=32))
    assert ATTN_P(mla0, 4, 1, 1)[3] > 0.0
    assert ADV(mla0, _dwl(batch=4, tp=4), t7).hbm_used_gb > 0.0

    lt_kw = {"num_layers": 4, "num_kv_heads": 0, "dcp_span": "tp_group"}
    lin_tp = FIN(make_profile(**lt_kw, num_attention_layers=0, num_linear_layers=4))
    assert vmem.dcp_divides_mesh(lin_tp, 8, 4, 1) is True
    tl_wl = WL(phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=1))
    rt, ht = vmem.collect_validation_reasons(q35, tl_wl, t7)
    assert ht
    assert "invalid_tiles_vmem_mib" in rt

    mb1 = {"num_layers": 4, "num_attention_heads": 8, "num_kv_heads": 4}
    mb = FIN(make_profile(**mb1, num_experts=8, top_k=2, num_linear_layers=2))
    kvh, dcp_w = (
        "kv_heads_not_divisible_by_tp",
        {"tp": 2, "pcp": 3, "dcp": 4, "kv_split": 1},
    )
    cases = (
        ({}, {"tp": 3}, "attn_heads_not_divisible_by_tp"),
        ({}, {"kv_split": 3}, "tp_not_divisible_by_kv_split"),
        ({}, dcp_w, kvh),
        ({}, {"tp": 2, "kv_split": 1, "dcp": 4}, "dcp_not_dividing_tp"),
        ({"num_kv_heads": 0}, {"kv_split": 2}, kvh),
        ({"linear_value_heads": 6}, {}, "linear_v_heads_not_divisible_by_tp"),
        ({"linear_key_heads": 6}, {}, "linear_k_heads_not_divisible_by_tp"),
        ({}, {"ep": 3}, "experts_not_divisible_by_ep"),
        ({"num_experts": 0, "top_k": 1}, {}, "top_k_exceeds_experts"),
        ({}, {"tp": 4, "ep": 8, "dp": 1}, "ep_exceeds_slice_ranks"),
        (
            {"num_experts": 12},
            {"tp": 4, "ep": 6, "dp": 2},
            "slice_ranks_not_divisible_by_ep",
        ),
        ({}, {"pp": 8}, "pp_exceeds_layers"),
    )
    for pkw, wkw, code in cases:
        wl_m = WL(phase="decode", **{"batch": 16, "tp": 8, "ep": 1, **wkw})
        assert code in vmem.mesh_divisibility_reasons(replace(mb, **pkw), wl_m)


def test_mhc_rejects_final_mixer() -> None:
    """Verify mHC hyper-connections reject unsupported has_final_mixer=True."""
    with pytest.raises((ValueError, errors.MegakernelConfigError)):
        specs.HyperConnectionSpec(
            kind="mhc", num_streams=4, sinkhorn_iters=4, has_final_mixer=True
        )


def test_hc_cross_kind_bool_order_qlora_and_mixed_int8_peak_flops() -> None:
    """Verify HC cross-kind rejection, Q-LoRA guard, and int8-act peak_flops cap."""
    bad_hc_cases: tuple[tuple[dict[str, object], str], ...] = (
        (
            {
                "kind": "lowrank",
                "num_streams": 4,
                "lowrank_dim": 64,
                "sinkhorn_iters": 4,
            },
            "sinkhorn_iters",
        ),
        (
            {"kind": "mhc", "num_streams": 4, "lowrank_dim": 64, "sinkhorn_iters": 4},
            "lowrank_dim",
        ),
        (
            {
                "kind": "mhc",
                "num_streams": 4,
                "sinkhorn_iters": 4,
                "has_final_mixer": 1,
            },
            "must be a bool",
        ),
    )
    for hc_kwargs, pat in bad_hc_cases:
        with pytest.raises(C_ERR, match=pat):
            HC(**cast("dict[str, Any]", hc_kwargs))

    qlora_only = make_profile(
        "qlora-only",
        q_lora_rank=512,
        kv_lora_rank=0,
        o_lora_rank=0,
        num_moe_layers=0,
        finalize=False,
    )
    with pytest.raises(C_ERR, match="q_lora_rank"):
        FIN(qlora_only)
    with pytest.raises(C_ERR, match="q_lora_rank"):
        vmem.validate_advise_inputs(qlora_only, WL(phase="decode", tp=4))
    with pytest.raises(U_ERR, match="q_lora_rank"):
        PARSE(_txt_cfg("dense", q_lora_rank=512), name="bad-qlora-hf")

    t7 = advisor.resolve_chip_spec("tpu7x")
    for w_dt in ("fp8", "mxfp4", "nvfp4", "fp4"):
        assert t7.peak_flops(w_dt, "int8") == min(
            t7.fp8_flops_per_s, t7.int8_flops_per_s
        )
    assert t7.peak_flops("fp8", "int8") == t7.int8_flops_per_s


def test_dense_subchannel_strategy_a_prices_bf16_matmul_peak() -> None:
    """Verify Strategy-A subchannel dequant prices dense matmul at BF16."""
    chip = make_chip()
    prof = make_profile(
        "dense-sub-a",
        num_layers=4,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=14336,
        weight_dtype="fp8",
        act_dtype="fp8",
        kv_dtype="fp8",
        weight_block_k=32,
    )
    prof_unblocked = replace(prof, weight_block_k=0)
    wl = _zwl("prefill", batch=1, isl=4096, tp=1, ep=1)
    ctx = _build_scope_context(prof, wl, chip)
    assert ctx.flops_dense > ctx.flops_kv > 0.0
    est = eval_per_op(prof, wl, chip)
    est_unblocked = eval_per_op(prof_unblocked, wl, chip)

    us_s = constants.MICROSECONDS_PER_SECOND
    exp_mxu_us = (
        (ctx.flops_dense - ctx.flops_kv) / chip.bf16_flops_per_s
        + ctx.flops_kv / chip.fp8_flops_per_s
    ) * us_s
    exp_delta_us = (
        (ctx.flops_dense - ctx.flops_kv)
        * (1.0 / chip.bf16_flops_per_s - 1.0 / chip.fp8_flops_per_s)
        * us_s
    )
    assert est.binding_unit == "matmul"
    assert est.compute_us == pytest.approx(exp_mxu_us, abs=TOL2)
    assert est.step_bound_us == pytest.approx(exp_mxu_us, abs=TOL2)
    assert est.compute_us - est_unblocked.compute_us == pytest.approx(
        exp_delta_us, abs=TOL2
    )
    assert est.step_floor_strict_us < est.step_bound_us <= est.step_upper_us

    for tok_len in (1, 4, 8, 16, 64, 512, 4096):
        wl_grid = _zwl("prefill", batch=1, isl=tok_len, tp=1, ep=1)
        est_grid = eval_per_op(prof, wl_grid, chip)
        assert (
            est_grid.step_floor_strict_us
            <= est_grid.step_bound_us
            <= est_grid.step_upper_us
        )
        assert est_grid.step_achievable_us <= est_grid.step_achievable_upper_us

    dsa_prof = make_profile(
        "dsa-sub-a",
        num_layers=4,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=32,
        head_dim=128,
        intermediate_size=14336,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        index_topk=128,
        index_head_dim=64,
        index_n_heads=8,
        num_indexer_layers=4,
        weight_dtype="fp8",
        act_dtype="fp8",
        kv_dtype="fp8",
        weight_block_k=32,
    )
    dsa_unblocked = replace(dsa_prof, weight_block_k=0)
    dsa_wl = _zwl("prefill", batch=1, isl=4096, tp=1, ep=1)
    dsa_ctx = _build_scope_context(dsa_prof, dsa_wl, chip)
    dsa_est = eval_per_op(dsa_prof, dsa_wl, chip)
    dsa_est_unblocked = eval_per_op(dsa_unblocked, dsa_wl, chip)
    exp_dsa_delta_us = (
        (dsa_ctx.flops_dense - dsa_ctx.flops_kv)
        * (1.0 / chip.bf16_flops_per_s - 1.0 / chip.fp8_flops_per_s)
        * us_s
    )
    assert dsa_est.compute_us - dsa_est_unblocked.compute_us == pytest.approx(
        exp_dsa_delta_us, abs=TOL2
    )
    assert dsa_est.chain_us - dsa_est_unblocked.chain_us == pytest.approx(
        exp_dsa_delta_us, abs=TOL2
    )
    assert (
        dsa_est.step_floor_strict_us <= dsa_est.step_bound_us <= dsa_est.step_upper_us
    )


def test_tpu7x_int8_fp8_peak_flops_matches_bf16_and_roofline() -> None:
    """Verify tpu7x int8+fp8 peak_flops matches bf16 while int4+fp8 stays fp8."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    rf_tpu7x = roofline_chips.CHIPS["tpu7x"]
    assert tpu7x.peak_flops("int8", "fp8") == tpu7x.bf16_flops_per_s
    assert (
        tpu7x.peak_flops("int8", "fp8")
        == rf_tpu7x.matmul_peak_kind(1.0, "a8", weight_dtype="int8")[1]
    )
    assert tpu7x.peak_flops("int4", "fp8") == tpu7x.fp8_flops_per_s
    assert (
        tpu7x.peak_flops("int4", "fp8")
        == rf_tpu7x.matmul_peak_kind(0.5, "a8", weight_dtype="int4")[1]
    )


def test_cost_model_priors_unfused_eager_gap_us_and_override() -> None:
    """Verify CostModelPriors.unfused_eager_gap_us sets eager gap unless overridden."""
    prof = make_profile(num_layers=2, hidden_size=512)
    chip = make_chip()
    eager_wl = _dwl(batch=4, tp=1, ep=1, dispatch_regime="unfused_eager")
    custom_gap = 2.0 * constants.UNFUSED_EAGER_GAP_US
    custom_priors = specs.CostModelPriors(unfused_eager_gap_us=custom_gap)
    default_res = roofline.resolve_launch_gap_spec(eager_wl, None)
    custom_res = roofline.resolve_launch_gap_spec(eager_wl, None, priors=custom_priors)
    assert default_res.nominal_us == constants.UNFUSED_EAGER_GAP_US
    assert custom_res.nominal_us == custom_gap
    assert custom_res.lo_us == custom_gap
    base_est = eval_per_op(prof, eager_wl, chip)
    custom_est = scope_map(
        roofline.evaluate_scopes_with_context(
            prof,
            eager_wl,
            chip,
            options=roofline.ScopeEvalOptions(priors=custom_priors),
        ).estimates
    )["per_op"]
    assert custom_est.launch_us == pytest.approx(
        float(custom_est.ops_per_step) * custom_gap
    )
    assert custom_est.launch_us > base_est.launch_us
    override_gap = constants.UNFUSED_EAGER_GAP_US / 2.0
    override_wl = replace(eager_wl, op_overhead_us=override_gap)
    override_res = roofline.resolve_launch_gap_spec(
        override_wl, None, priors=custom_priors
    )
    assert override_res.nominal_us == override_gap


def test_measurements_source_image_provenance_round_trip() -> None:
    """Verify MeasurementsData.source_image loads, formats, and surfaces in advice."""
    img_tag = "vllm-tpu:node1-test"
    payload: dict[str, object] = {
        "schema": specs.MEASUREMENTS_SCHEMA,
        "source": {
            "kind": "xplane",
            "file": "trace.pb",
            "image": img_tag,
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
            "phase": "decode",
        },
        "launch_gap_us": {"p50": 1.0, "p90": 2.0, "n": 4},
    }
    meas = specs.load_measurements(
        payload,
        chip_name="tpu7x",
        model_name="qwen3.5-397b",
        phase_name="decode",
    )
    assert meas.source_image == img_tag
    assert f"[image={img_tag}]" in specs.format_measurements_source(meas)
    rep = ADV(
        RES("qwen3.5-397b"), _dwl(batch=16, tp=8, ep=8), make_chip(), measurements=meas
    )
    assert f"[image={img_tag}]" in rep.measurements_source


def test_bare_sub_byte_kv_dtypes_pricing_and_core_legality() -> None:
    """Verify bare int4/nvfp4/mxfp4 kv_dtype sizing, zero Hadamard, and core gate."""
    base = make_profile(
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        weight_dtype="bf16",
    )
    qwen = RES("qwen3.5-397b")
    wl = _dwl(batch=8, tp=4, ep=1, context=1024)
    chip = make_chip()
    for kv_dt in ("int4", "nvfp4", "mxfp4"):
        prof = FIN(replace(base, kv_dtype=kv_dt))
        assert prof.kv_dtype == kv_dt
        assert RES(qwen, kv_dtype=kv_dt).kv_dtype == kv_dt
        assert roofline.compute_hadamard_kv_bf16_flops(kv_dt, (4, 1, 128), 8, 4) == 0.0
        canon_dt, tok_bytes = roofline.kv_bytes_per_token(
            prof, wl, 1, constants.DTYPE_BYTES[kv_dt], 1
        )
        assert canon_dt == kv_dt
        assert tok_bytes == pytest.approx(
            2.0 * float(prof.head_dim) * constants.DTYPE_BYTES[kv_dt]
        )
        rep = ADV(prof, wl, chip)
        assert rep.hbm_fits is True
        ws_est = scope_map(rep.scopes)["whole_step"]
        assert ws_est.support == "outside_core_limits"
        assert "kv_or_state_dtype_not_in_core" in ws_est.blockers


def test_recommend_parallelism_accepts_measurements_data_and_mapping() -> None:
    """Verify recommend_parallelism scopes both MeasurementsData and mapping inputs."""
    qwen = RES("qwen3.5-397b")
    meas_dict: dict[str, object] = {
        "schema": specs.MEASUREMENTS_SCHEMA,
        "source": {
            "kind": "xplane",
            "file": "rec_trace.pb",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
            "phase": "decode",
        },
        "launch_gap_us": {"p50": 1.0, "p90": 2.0, "n": 4},
    }
    meas_obj = specs.load_measurements(
        meas_dict, chip_name="tpu7x", model_name="qwen3.5-397b", phase_name="decode"
    )
    opts = advisor.ParallelismSearchOptions(phase="decode")
    rec_obj = advisor.recommend_parallelism(
        qwen, "tpu7x", options=opts, measurements=meas_obj
    )
    rec_opt = advisor.recommend_parallelism(
        qwen,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(phase="decode", measurements=meas_obj),
    )
    rec_map = advisor.recommend_parallelism(
        qwen, "tpu7x", options=opts, measurements=meas_dict
    )
    assert rec_obj == rec_opt == rec_map
    with pytest.raises(C_ERR, match="chip"):
        advisor.recommend_parallelism(qwen, "v6e", options=opts, measurements=meas_dict)


def test_subchannel_strategy_b_strict_scales_by_vector_width() -> None:
    """Verify strict Strategy B scales by VECTOR_MAX_ELEMENTS_PER_WORD over grid."""
    vec_rate = make_vector_chip().vector_f32_ops_per_s
    streamed_elems = 1_000_000.0
    matmul_flops = 4_000_000.0
    pack = float(constants.VECTOR_MAX_ELEMENTS_PER_WORD)
    for block_k, weight_bytes in itertools.product((32, 64, 128), (0.5, 1.0)):
        spec = DQ_SP(
            streamed_elems=streamed_elems,
            block_k=block_k,
            weight_bytes=weight_bytes,
        )
        strict_time = DEQ(spec, matmul_flops, vec_rate, strict=True)
        est_time = DEQ(spec, matmul_flops, vec_rate, strict=False)
        strict_strats = _subchannel_dequant_strategies_s(
            spec, matmul_flops, vec_rate, strict=True
        )
        est_strats = _subchannel_dequant_strategies_s(
            spec, matmul_flops, vec_rate, strict=False
        )
        assert strict_strats[1] < strict_strats[0]
        assert est_strats[1] < est_strats[0]
        assert strict_time == pytest.approx(est_time / pack)
        assert strict_strats[1] == pytest.approx(est_strats[1] / pack)
