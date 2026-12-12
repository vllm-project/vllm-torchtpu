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
"""Oracle and invariance tests for MiniMax-M3.1-Flash pure-physics roofline."""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import (
    FIXTURES_DIR,
    SWIGLU_MATS,
    UNIT_BYTE_TOL,
    UNIT_DTYPES,
    UNIT_PARALLEL,
    assert_pp_stage_weight_conservation,
    load_locked_config,
    load_locked_draft_config,
    make_scenario,
    modules_by_name,
    override_locked_config,
    run_cli_json,
)
from vllm_torchtpu.roofline import cli
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    BIN_MEBI,
    FP4_BYTES,
    FP8_BYTES,
    INT4_PER_TOKEN_HEAD_KV_DTYPE,
    MATMUL_FLOP_PER_MAC,
    MXFP8_BYTES,
    NVFP4_BYTES,
    UNIT_GIBI,
)
from vllm_torchtpu.roofline.geometry import config_has_routed_experts
from vllm_torchtpu.roofline.hf_loader import audit_hf_config
from vllm_torchtpu.roofline.modules import (
    draft_kv_dtypes,
    kv_bytes_per_token_per_layer,
    resolve_mtp_dtypes,
)
from vllm_torchtpu.roofline.partition import stage_slice_geometry

_MAIN_FIXTURE = "minimax_m3_1_flash.json"
_DRAFT_FIXTURE = "minimax_m3_1_flash_dspark.json"
_HF_REPO = "MiniMaxAI/MiniMax-M3.1-Flash"
_TPU_CHIP = rf.CHIPS["tpu7x"]

# Independent closed-form MiniMax-M3.1-Flash geometry constants from HF config.
_NUM_LAYERS = 60
_DENSE_LAYERS = 3
_MOE_LAYERS = 57
_HIDDEN_SIZE = 6144
_VOCAB_SIZE = 200064
_NUM_HEADS = 64
_NUM_KV_HEADS = 4
_HEAD_DIM = 128
_INDEX_HEADS = 4
_INDEX_DIM = 128
_DENSE_INTER = 12288
_MOE_INTER = 3072
_SHARED_INTER = 3072
_NUM_EXPERTS = 128
_TOP_K = 4
_SPARSE_BLOCK_SIZE = 128
_SPARSE_TOPK_BLOCKS = 16
_SPARSE_LOCAL_BLOCK = 1
_DSPARK_LAYERS = 5
_DSPARK_DENSE_INTER = 12288
_DSPARK_SWA = 4096
_DSPARK_BLOCK_SIZE = 7
_DSPARK_TARGET_LAYERS = 5
_DSPARK_MARKOV_RANK = 256
_HALF_LAYERS = _NUM_LAYERS // 2
_KV_TEST_CONTEXT = 8192
_BOUND_EPS = 1e-12
_EXPECTED_ROUTED_NVFP4_GIB = 216.421875
_EXPECTED_DSPARK_FC_MIB = 360.0
_EXPECTED_DCP_SPLITS = {2, 4, 8}
_ALT_LOCAL_BLOCK = 1
_ALT_INIT_BLOCK = 3
_MSA_ATTENDED_BUDGET = (_SPARSE_TOPK_BLOCKS + _SPARSE_LOCAL_BLOCK) * _SPARSE_BLOCK_SIZE
_MSA_OVER_BUDGET_CTX = 4096
_DRAFT_KV_TEST_TP = 2
_DRAFT_KV_TEST_BATCH = 4
_SPEC_TEST_BATCH = 16
_SPEC_TEST_CONTEXT = 65536
_SPEC_KV_SPLIT = 4


def _dtype_args(**overrides: str | None) -> argparse.Namespace:
    """Build a Namespace with only flags read by resolve_dtypes_from_args."""
    defaults: dict[str, str | None] = {
        "weight_dtype": None,
        "expert_weight_dtype": None,
        "aux_dtype": None,
        "kv_dtype": None,
        "state_dtype": None,
        "draft_kv_dtype": None,
        "act_dtype": None,
    }
    return argparse.Namespace(**{**defaults, **overrides})


def _load_mm31_configs() -> tuple[dict[str, object], dict[str, object]]:
    """Load authentic MiniMax-M3.1-Flash target and companion draft JSON configs."""
    main_cfg = load_locked_config(_MAIN_FIXTURE)
    draft_cfg = load_locked_draft_config(_MAIN_FIXTURE)
    assert draft_cfg is not None
    return main_cfg, draft_cfg


def _int4_kv_dtypes(main_cfg: dict[str, object]) -> rf.Dtypes:
    """Return MiniMax-M3.1-Flash Dtypes overridden with int4_per_token_head KV."""
    return replace(
        rf.dtypes_from_hf_config(main_cfg),
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )


def _hbm_kv(
    geom: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    par: rf.Parallel,
    *,
    include_mtp_kv: bool,
) -> float:
    """Return per-core KV bytes at batch=8 and _KV_TEST_CONTEXT."""
    return rf.hbm_breakdown_per_core_bytes(
        geom,
        dtypes,
        par,
        rf.SeqKvLayout(
            8,
            _KV_TEST_CONTEXT,
            include_mtp_kv=include_mtp_kv,
        ),
        chip=_TPU_CHIP,
    ).kv


def _kv_parts(
    geom: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    par: rf.Parallel,
    *,
    offload: bool | None = None,
) -> tuple[float, float]:
    """Return (linear, fixed) KV bytes per core at _KV_TEST_CONTEXT."""
    if offload is None:
        return rf.kv_bytes_per_core_parts(
            geom, dtypes, par, _KV_TEST_CONTEXT, chip=_TPU_CHIP, include_mtp_kv=True
        )
    return rf.kv_bytes_per_core_parts(
        geom,
        dtypes,
        par,
        _KV_TEST_CONTEXT,
        chip=_TPU_CHIP,
        include_mtp_kv=True,
        kv_offload_enabled=offload,
    )


def _assert_tier0_inspect(
    capsys: pytest.CaptureFixture[str],
    *extra_args: str,
) -> dict[str, object]:
    """Run CLI inspect on MiniMax-M3.1-Flash and assert clean tier0_ready output."""
    payload = run_cli_json(
        capsys,
        ["inspect", "--config", str(FIXTURES_DIR / _MAIN_FIXTURE), *extra_args],
    )
    assert isinstance(payload, dict)
    assert payload["onboarding_tier"] == "tier0_ready"
    assert payload["canonical_id"] == "minimax_m3_vl"
    assert payload["unmapped_structural_keys"] == []
    assert payload["blocking_reasons"] == []
    return payload


def _assert_trunk_oracle(trunk_geom: rf.ModelGeometry) -> float:
    """Assert MiniMax-M3.1-Flash trunk geometry and parameter conservation."""
    assert trunk_geom.num_layers == _NUM_LAYERS
    assert trunk_geom.ffn_layer_counts() == (_MOE_LAYERS, _DENSE_LAYERS)
    assert trunk_geom.dense_inter == _DENSE_INTER
    assert trunk_geom.moe_inter == _MOE_INTER
    assert trunk_geom.shared_inter == _SHARED_INTER
    assert trunk_geom.index_n_heads == _INDEX_HEADS
    assert trunk_geom.index_head_dim == _INDEX_DIM
    assert trunk_geom.sparse_attn is not None
    assert trunk_geom.sparse_attn.kind == "msa"
    assert trunk_geom.sparse_attn.sparse_block_size == _SPARSE_BLOCK_SIZE
    assert trunk_geom.sparse_attn.sparse_topk_blocks == _SPARSE_TOPK_BLOCKS
    assert trunk_geom.sparse_attn.sparse_local_block == _SPARSE_LOCAL_BLOCK
    assert trunk_geom.sparse_attn.dcp_span == "tp"
    assert trunk_geom.sparse_attn.index_cache_sharded is False

    exp_main_attn = float(
        _NUM_LAYERS
        * (
            _NUM_HEADS * _HEAD_DIM
            + 2 * _NUM_KV_HEADS * _HEAD_DIM
            + _NUM_HEADS * _HEAD_DIM
        )
        * _HIDDEN_SIZE
    )
    exp_main_index = float(
        _NUM_LAYERS * (_INDEX_HEADS * _INDEX_DIM + _INDEX_DIM) * _HIDDEN_SIZE
    )
    exp_dense_ffn = float(_DENSE_LAYERS * SWIGLU_MATS * _DENSE_INTER * _HIDDEN_SIZE)
    exp_shared_ffn = float(_MOE_LAYERS * SWIGLU_MATS * _SHARED_INTER * _HIDDEN_SIZE)
    exp_routed_ffn = float(
        _MOE_LAYERS * _NUM_EXPERTS * SWIGLU_MATS * _MOE_INTER * _HIDDEN_SIZE
    )
    exp_router = float(_MOE_LAYERS * _HIDDEN_SIZE * _NUM_EXPERTS)
    exp_embed = float(_VOCAB_SIZE * _HIDDEN_SIZE)
    exp_trunk_total = (
        exp_main_attn
        + exp_main_index
        + exp_dense_ffn
        + exp_shared_ffn
        + exp_routed_ffn
        + exp_router
        + 2.0 * exp_embed
    )
    exp_inactive_routed = float(
        _MOE_LAYERS * (_NUM_EXPERTS - _TOP_K) * SWIGLU_MATS * _MOE_INTER * _HIDDEN_SIZE
    )

    trunk_params = rf.param_counts(trunk_geom)
    assert trunk_params.attention == pytest.approx(exp_main_attn + exp_main_index)
    assert trunk_params.dense_ffn == pytest.approx(exp_dense_ffn)
    assert trunk_params.moe_shared_ffn == pytest.approx(exp_shared_ffn)
    assert trunk_params.moe_routed_ffn == pytest.approx(exp_routed_ffn)
    assert trunk_params.router == pytest.approx(exp_router)
    assert trunk_params.embedding == pytest.approx(exp_embed)
    assert trunk_params.lm_head == pytest.approx(exp_embed)
    assert trunk_params.total_params == pytest.approx(exp_trunk_total)
    assert (trunk_params.active_params_per_token - trunk_params.embedding) == (
        pytest.approx(exp_trunk_total - exp_inactive_routed - exp_embed)
    )
    assert (trunk_params.moe_routed_ffn * NVFP4_BYTES) / UNIT_GIBI == pytest.approx(
        _EXPECTED_ROUTED_NVFP4_GIB
    )
    trunk_unit_hbm = rf.hbm_breakdown_per_core_bytes(
        trunk_geom, UNIT_DTYPES, UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=_TPU_CHIP
    )
    assert abs(trunk_params.total_params - trunk_unit_hbm.weights) <= UNIT_BYTE_TOL
    return exp_trunk_total


def _assert_dspark_oracle(
    full_geom: rf.ModelGeometry,
    exp_trunk_total: float,
) -> None:
    """Assert companion DSpark structure and exact parameter conservation."""
    assert full_geom.draft is not None
    assert full_geom.draft.kind == "dspark"
    assert full_geom.draft.num_layers == _DSPARK_LAYERS
    assert full_geom.draft.dense_inter == _DSPARK_DENSE_INTER
    assert full_geom.draft.sliding_window == _DSPARK_SWA
    assert full_geom.draft.block_size == _DSPARK_BLOCK_SIZE
    assert full_geom.draft.fc_in_mult == _DSPARK_TARGET_LAYERS
    assert full_geom.draft.markov_rank == _DSPARK_MARKOV_RANK
    assert full_geom.draft.draft_kv_dtype == "fp8"
    assert full_geom.draft.skip_draft_kv_on_offload is True
    assert full_geom.draft.single_row_lm_head_verify is True
    assert full_geom.draft.attn_output_gate is False

    exp_dspark_attn = float(
        _DSPARK_LAYERS
        * (
            _NUM_HEADS * _HEAD_DIM
            + 2 * _NUM_KV_HEADS * _HEAD_DIM
            + _NUM_HEADS * _HEAD_DIM
        )
        * _HIDDEN_SIZE
    )
    exp_dspark_mlp = float(
        _DSPARK_LAYERS * SWIGLU_MATS * _DSPARK_DENSE_INTER * _HIDDEN_SIZE
    )
    exp_dspark_fc = float(_DSPARK_TARGET_LAYERS * _HIDDEN_SIZE * _HIDDEN_SIZE)
    exp_dspark_markov = float(2 * _VOCAB_SIZE * _DSPARK_MARKOV_RANK)
    exp_dspark_total = (
        exp_dspark_attn + exp_dspark_mlp + exp_dspark_fc + exp_dspark_markov
    )

    full_params = rf.param_counts(full_geom)
    assert full_params.mtp == pytest.approx(exp_dspark_total)
    assert (
        (full_params.mtp - exp_dspark_attn - exp_dspark_mlp - exp_dspark_markov)
        * BF16_BYTES
    ) / BIN_MEBI == pytest.approx(_EXPECTED_DSPARK_FC_MIB)
    assert full_params.total_params == pytest.approx(exp_trunk_total + exp_dspark_total)
    full_unit_hbm = rf.hbm_breakdown_per_core_bytes(
        full_geom, UNIT_DTYPES, UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=_TPU_CHIP
    )
    assert abs(full_params.total_params - full_unit_hbm.weights) <= UNIT_BYTE_TOL


def test_minimax_m31_flash_oracle_and_dspark_conservation() -> None:
    """Verify exact MiniMax-M3.1-Flash param, audit, dtype, and DSpark oracles."""
    main_cfg, draft_cfg = _load_mm31_configs()

    identity = rf.resolve_model_identity(main_cfg, model_ref=_HF_REPO)
    assert identity.canonical_id == "minimax_m3_vl"
    assert identity.hf_repo == _HF_REPO

    for candidate_draft in (None, draft_cfg):
        audit = audit_hf_config(
            main_cfg, model_ref=_HF_REPO, draft_config=candidate_draft
        )
        assert audit.onboarding_tier == "tier0_ready"
        assert audit.unmapped_structural_keys == ()
        assert audit.blocking_reasons == ()

    dtypes = rf.dtypes_from_hf_config(main_cfg)
    assert dtypes.w_dense == pytest.approx(MXFP8_BYTES)
    assert dtypes.w_dense_dtype == "mxfp8"
    assert dtypes.w_expert == pytest.approx(NVFP4_BYTES)
    assert dtypes.w_expert_dtype == "nvfp4"
    assert dtypes.w_aux == pytest.approx(BF16_BYTES)
    assert dtypes.lm_head == pytest.approx(BF16_BYTES)
    assert dtypes.act == "a8"

    trunk_geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO)
    exp_trunk_total = _assert_trunk_oracle(trunk_geom)
    full_geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    _assert_dspark_oracle(full_geom, exp_trunk_total)


@pytest.mark.parametrize(
    ("tp", "kv_split", "exp_fp8_bytes", "exp_int4_bytes"),
    [
        (8, 1, 640.0, 204.0),
        (8, 2, 640.0, 204.0),
        (4, 1, 640.0, 204.0),
        (8, 4, 640.0, 340.0),
        (8, 8, 1152.0, 612.0),
    ],
)
def test_minimax_m31_msa_kv_bytes_by_tp_and_kv_split(
    tp: int,
    kv_split: int,
    exp_fp8_bytes: float,
    exp_int4_bytes: float,
) -> None:
    """Verify physical FP8 and int4_per_token_head MSA KV byte formulas."""
    main_cfg = load_locked_config(_MAIN_FIXTURE)
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO)
    fp8_dt = replace(
        rf.dtypes_from_hf_config(main_cfg),
        kv=FP8_BYTES,
        kv_dtype="fp8",
        kv_source="flag",
    )
    int4_dt = _int4_kv_dtypes(main_cfg)
    par = rf.Parallel(tp=tp, kv_split=kv_split)
    assert kv_bytes_per_token_per_layer(
        geom, fp8_dt, par, "gqa", physical=True, chip=_TPU_CHIP
    ) == pytest.approx(exp_fp8_bytes)
    assert kv_bytes_per_token_per_layer(
        geom, int4_dt, par, "gqa", physical=True, chip=_TPU_CHIP
    ) == pytest.approx(exp_int4_bytes)


@pytest.mark.parametrize("kv_split", [1, 2, 4, 8])
def test_minimax_m31_dspark_spec_cycle_floor_by_kv_split(kv_split: int) -> None:
    """Verify TP8 with DCP=1/2/4/8 DSpark spec cycles evaluate with bound <= est."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    int4_dt = _int4_kv_dtypes(main_cfg)
    spec = rf.SpecShape(batch=16, context=65536, spec_k=_DSPARK_BLOCK_SIZE)
    opts = rf.FloorOptions(dtypes=int4_dt, topology=rf.TOPOLOGIES["2x2x1"])
    par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=kv_split)
    floor_res = rf.spec_cycle_floor(geom, _TPU_CHIP, par, spec, opts)
    assert floor_res.hard_floor_s > 0.0
    assert floor_res.hard_floor_s <= floor_res.serial_estimate_s + _BOUND_EPS


def test_minimax_m31_dcp4_dcp8_dspark_offload_and_solver() -> None:
    """Verify offload KV skip and TP8xDCP2/4/8 layout enumeration on 2x2x1."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    int4_dt = _int4_kv_dtypes(main_cfg)

    par_dcp4 = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=4)
    assert _hbm_kv(geom, int4_dt, par_dcp4, include_mtp_kv=True) > _hbm_kv(
        geom, int4_dt, par_dcp4, include_mtp_kv=False
    )
    lin_res, fix_res = rf.kv_bytes_per_core_parts(
        geom,
        int4_dt,
        par_dcp4,
        _KV_TEST_CONTEXT,
        chip=_TPU_CHIP,
        include_mtp_kv=True,
        kv_offload_enabled=False,
    )
    assert rf.kv_bytes_per_core_parts(
        geom,
        int4_dt,
        par_dcp4,
        _KV_TEST_CONTEXT,
        chip=_TPU_CHIP,
        include_mtp_kv=True,
        kv_offload_enabled=True,
    ) == (pytest.approx(lin_res), pytest.approx(0.0))
    assert fix_res > 0.0
    assert geom.draft is not None
    lin_draft_geom = replace(
        geom,
        draft=replace(geom.draft, layer_kind="full_attention", sliding_window=0),
    )
    lin_off, _ = _kv_parts(lin_draft_geom, int4_dt, par_dcp4, offload=True)
    lin_no_off, _ = _kv_parts(lin_draft_geom, int4_dt, par_dcp4, offload=False)
    assert lin_off < lin_no_off

    scenario = make_scenario(
        "mm31_int4_dcp",
        isl=65536,
        osl=512,
        prefix_hit_rate=0.5,
        accept_len=4.0,
        concurrencies=(16, 48),
        kv_offload_gb=440.0,
        spec_tokens=_DSPARK_BLOCK_SIZE,
    )
    plan = rf.solve_serving_plan(
        geom,
        int4_dt,
        _TPU_CHIP,
        scenario,
        rf.SolveOptions(
            mode="mixed",
            max_chips=4,
            decode_topology="2x2x1",
            compute_crossovers=False,
        ),
    )
    dcp_values = {pt.decode_pool.kv_split for pt in plan.candidates if pt.decode_pool}
    assert _EXPECTED_DCP_SPLITS.issubset(dcp_values)


def test_minimax_m31_pp_slicing_and_cli_inspect(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify PP stage slicing conserves MSA/DSpark weights and CLI inspect passes."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    stage0 = stage_slice_geometry(geom, 0, _HALF_LAYERS)
    stage1 = stage_slice_geometry(geom, _HALF_LAYERS, _NUM_LAYERS)
    assert stage0.draft is None
    assert stage1.draft == geom.draft
    assert stage0.ffn_layer_counts() == (_HALF_LAYERS - _DENSE_LAYERS, _DENSE_LAYERS)
    assert stage1.ffn_layer_counts() == (_HALF_LAYERS, 0)
    assert stage0.sparse_attn is not None
    assert stage1.sparse_attn is not None
    assert len(stage0.sparse_attn.kv_source_layer_ids) == _HALF_LAYERS
    assert len(stage1.sparse_attn.kv_source_layer_ids) == _HALF_LAYERS

    assert_pp_stage_weight_conservation(
        geom,
        [stage0, stage1],
        _int4_kv_dtypes(main_cfg),
        rf.Parallel(tp=8, ep=8, pp=1, moe="ep", kv_split=4),
        rf.SeqKvLayout(
            1, _KV_TEST_CONTEXT, physical_kv_layout=True, include_mtp_kv=True
        ),
        chip=_TPU_CHIP,
    )
    _assert_tier0_inspect(capsys)


def test_non_minimax_dense_swa_draft_defaults_and_cli_kv_override(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify non-MiniMax dense+SWA DSpark defaults and CLI --kv-dtype override."""
    main_cfg, _ = _load_mm31_configs()
    generic_draft = {
        "architectures": ["GenericDenseSwaDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": 128,
    }
    generic_geom = rf.from_hf_config(main_cfg, draft_config=generic_draft)
    assert generic_geom.draft is not None
    assert generic_geom.draft.draft_kv_dtype == ""
    assert generic_geom.draft.skip_draft_kv_on_offload is False
    assert generic_geom.draft.single_row_lm_head_verify is False

    def _explain_draft_swa_hbm(*extra: str) -> float:
        """Return draft_swa HBM bytes from CLI explain with optional KV flags."""
        argv = [
            "explain",
            "--config",
            str(FIXTURES_DIR / _MAIN_FIXTURE),
            "--draft-config",
            str(FIXTURES_DIR / _DRAFT_FIXTURE),
            "--tp",
            "2",
            "--batch",
            "4",
            "--context",
            "1024",
            "--spec-window",
            "7",
            *extra,
        ]
        rows = run_cli_json(capsys, argv)
        assert isinstance(rows, list)
        return float(next(r["hbm_bytes"] for r in rows if r["name"] == "draft_swa"))

    default_draft_swa = _explain_draft_swa_hbm()
    assert _explain_draft_swa_hbm("--kv-dtype", "bf16") == pytest.approx(
        default_draft_swa
    )
    assert _explain_draft_swa_hbm("--draft-kv-dtype", "bf16") > default_draft_swa


def test_draft_kv_dtype_normalization_and_validation() -> None:
    """Verify draft_kv_dtype normalizes case/whitespace and rejects unknown values."""
    main_cfg, draft_cfg = _load_mm31_configs()
    fp8_draft = {**draft_cfg, "draft_kv_dtype": " FP8 "}
    bf16_draft = {**draft_cfg, "draft_kv_dtype": " BF16 "}
    norm_geom = rf.from_hf_config(main_cfg, draft_config=fp8_draft)
    bf16_geom = rf.from_hf_config(main_cfg, draft_config=bf16_draft)
    assert norm_geom.draft is not None
    assert norm_geom.draft.draft_kv_dtype == "fp8"
    dt_fp8 = rf.dtypes_from_hf_config(main_cfg, draft_config=fp8_draft)
    assert dt_fp8.draft_kv_dtype == "fp8"
    assert dt_fp8.draft_kv_source == "draft_config"

    par_tp2 = rf.Parallel(
        tp=_DRAFT_KV_TEST_TP, ep=_DRAFT_KV_TEST_TP, moe="ep", kv_split=1
    )
    spec = rf.SpecShape(
        batch=_DRAFT_KV_TEST_BATCH,
        context=_KV_TEST_CONTEXT,
        spec_k=_DSPARK_BLOCK_SIZE,
    )
    floor_fp8 = rf.spec_cycle_floor(
        norm_geom, _TPU_CHIP, par_tp2, spec, rf.FloorOptions(dtypes=dt_fp8)
    )
    floor_bf16 = rf.spec_cycle_floor(
        bf16_geom,
        _TPU_CHIP,
        par_tp2,
        spec,
        rf.FloorOptions(
            dtypes=rf.dtypes_from_hf_config(main_cfg, draft_config=bf16_draft)
        ),
    )
    assert floor_fp8.hard_floor_s > 0.0
    swa_fp8 = next(m.hbm_bytes for m in floor_fp8.modules if m.name == "draft_swa")
    swa_bf16 = next(m.hbm_bytes for m in floor_bf16.modules if m.name == "draft_swa")
    expected_delta = float(
        _DSPARK_LAYERS
        * _DRAFT_KV_TEST_BATCH
        * _DSPARK_SWA
        * 2
        * (_NUM_KV_HEADS // _DRAFT_KV_TEST_TP)
        * _HEAD_DIM
    ) * (BF16_BYTES - FP8_BYTES)
    assert (swa_bf16 - swa_fp8) == pytest.approx(expected_delta)

    for bad_val in ("  ", "fp99"):
        with pytest.raises(ValueError, match="draft_kv_dtype"):
            rf.from_hf_config(
                main_cfg, draft_config={**draft_cfg, "draft_kv_dtype": bad_val}
            )


def test_msa_sparse_attention_freq_boolean_mask() -> None:
    """Verify boolean sparse_attention_freq preserves sparse layer IDs and types."""
    bool_mask = [idx % 2 == 0 for idx in range(_NUM_LAYERS)]
    cfg = override_locked_config(
        _MAIN_FIXTURE,
        {
            "text_config": {
                "sparse_attention_config": {"sparse_attention_freq": bool_mask}
            }
        },
    )
    geom = rf.from_hf_config(cfg)

    expected_sparse_ids = tuple(range(0, _NUM_LAYERS, 2))
    expected_layer_types = tuple(
        "sparse_gqa" if idx % 2 == 0 else "full_attention" for idx in range(_NUM_LAYERS)
    )
    assert geom.sparse_attn is not None
    assert geom.sparse_attn.kv_source_layer_ids == expected_sparse_ids
    assert geom.sparse_attn.index_source_layer_ids == expected_sparse_ids
    assert geom.layer_types == expected_layer_types


@pytest.mark.parametrize(
    "missing_key",
    [
        "sparse_block_size",
        "sparse_topk_blocks",
        "sparse_num_index_heads",
        "sparse_index_dim",
    ],
)
def test_msa_sparse_config_requires_positive_dimensions(missing_key: str) -> None:
    """Verify MSA sparse_attention_config fails closed on missing or zero dims."""
    bad_cfg = override_locked_config(
        _MAIN_FIXTURE,
        {"text_config": {"sparse_attention_config": {missing_key: 0}}},
    )
    with pytest.raises(rf.UnsupportedArchitectureError, match=missing_key):
        rf.from_hf_config(bad_cfg)


@pytest.mark.parametrize(
    ("mutator_kind", "bad_value", "match_pattern"),
    [
        ("moe_layer_freq", [1] * (_NUM_LAYERS - 1), "moe_layer_freq"),
        ("moe_layer_freq", [2] + [1] * (_NUM_LAYERS - 1), "moe_layer_freq"),
        ("moe_layer_freq", ["bad"] + [1] * (_NUM_LAYERS - 1), "moe_layer_freq"),
        ("sparse_attention_freq", [1] * (_NUM_LAYERS - 1), "sparse_attention_freq"),
        (
            "sparse_attention_freq",
            [2] + [1] * (_NUM_LAYERS - 1),
            "sparse_attention_freq",
        ),
        (
            "sparse_attention_freq",
            ["bad"] + [1] * (_NUM_LAYERS - 1),
            "sparse_attention_freq",
        ),
        (
            "sparse_attention_freq",
            [1.5] + [1] * (_NUM_LAYERS - 1),
            "sparse_attention_freq",
        ),
        ("sparse_attention_freq", "bad", "sparse_attention_freq"),
    ],
)
def test_minimax_m31_fail_closed_layer_frequencies(
    mutator_kind: str,
    bad_value: object,
    match_pattern: str,
) -> None:
    """Verify moe_layer_freq and sparse_attention_freq lengths/values fail closed."""
    text_override: dict[str, object] = (
        {"moe_layer_freq": bad_value}
        if mutator_kind == "moe_layer_freq"
        else {"sparse_attention_config": {"sparse_attention_freq": bad_value}}
    )
    bad_cfg = override_locked_config(_MAIN_FIXTURE, {"text_config": text_override})
    with pytest.raises(ValueError, match=match_pattern):
        rf.from_hf_config(bad_cfg)


def test_msa_rejects_index_value_score_type_reward_heads_and_gate_conflict() -> None:
    """MSA fails closed on stored index values, bad score_type, reward heads, gate."""
    cases: tuple[tuple[dict[str, object], type[Exception], str], ...] = (
        (
            {
                "text_config": {
                    "sparse_attention_config": {
                        "sparse_disable_index_value": [0] + [1] * (_NUM_LAYERS - 1)
                    }
                }
            },
            rf.UnsupportedArchitectureError,
            "sparse_disable_index",
        ),
        (
            {
                "text_config": {
                    "sparse_attention_config": {
                        "sparse_score_type": "unsupported_kernel_score"
                    }
                }
            },
            rf.UnsupportedArchitectureError,
            "sparse_score_type",
        ),
        ({"num_reward_heads": 2}, rf.UnsupportedArchitectureError, "num_reward_heads"),
        (
            {"text_config": {"attn_output_gate": True, "attention_output_gate": False}},
            ValueError,
            "Conflicting",
        ),
    )
    for overrides, exc_type, match_pattern in cases:
        with pytest.raises(exc_type, match=match_pattern):
            rf.from_hf_config(override_locked_config(_MAIN_FIXTURE, overrides))


def test_minimax_m31_hybrid_mxfp8_dense_and_nvfp4_routed_subchannel_scaling() -> None:
    """Verify MXFP8 dense keeps block scaling while unpacked NVFP4 routed skips it."""
    main_cfg = load_locked_config(_MAIN_FIXTURE)
    geom_blk32 = rf.from_hf_config(main_cfg, model_ref=_HF_REPO)
    geom_blk1 = replace(geom_blk32, weight_block_size=(1, 1))
    dtypes = rf.dtypes_from_hf_config(main_cfg)
    assert dtypes.w_dense_dtype == "mxfp8"
    assert dtypes.w_expert_dtype == "nvfp4"

    native_fp4_chip = replace(_TPU_CHIP, fp4_flops=_TPU_CHIP.fp8_flops)
    parallel = rf.Parallel(tp=8, ep=8, moe="ep")
    shape = rf.StepShape(batch=1, rows_per_seq=1, context=1024)

    mods_tpu_blk32 = modules_by_name(
        geom_blk32, parallel, shape, dtypes, chip=_TPU_CHIP
    )
    mods_tpu_blk1 = modules_by_name(geom_blk1, parallel, shape, dtypes, chip=_TPU_CHIP)
    assert mods_tpu_blk32["gqa"].vector_flops > mods_tpu_blk1["gqa"].vector_flops
    assert mods_tpu_blk32["mlp"].vector_flops > mods_tpu_blk1["mlp"].vector_flops

    routed_blk32 = replace(geom_blk32, shared_inter=0)
    routed_blk1 = replace(geom_blk1, shared_inter=0)
    routed_tpu_blk32 = modules_by_name(
        routed_blk32, parallel, shape, dtypes, chip=_TPU_CHIP
    )
    routed_tpu_blk1 = modules_by_name(
        routed_blk1, parallel, shape, dtypes, chip=_TPU_CHIP
    )
    assert routed_tpu_blk32["moe"].vector_flops == pytest.approx(
        routed_tpu_blk1["moe"].vector_flops
    )
    assert routed_tpu_blk32["moe"].strict_vector_flops == pytest.approx(
        routed_tpu_blk1["moe"].strict_vector_flops
    )

    routed_native_blk32 = modules_by_name(
        routed_blk32, parallel, shape, dtypes, chip=native_fp4_chip
    )
    routed_native_blk1 = modules_by_name(
        routed_blk1, parallel, shape, dtypes, chip=native_fp4_chip
    )
    assert (
        routed_native_blk32["moe"].vector_flops > routed_native_blk1["moe"].vector_flops
    )


def test_minimax_m31_skip_draft_kv_on_offload_zero_fixed() -> None:
    """Verify skip_draft_kv_on_offload zeroes fixed draft SWA KV on offload."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    assert geom.draft is not None
    assert geom.draft.skip_draft_kv_on_offload is True

    int4_dt = _int4_kv_dtypes(main_cfg)
    par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=4)
    _, fixed_offload = _kv_parts(geom, int4_dt, par, offload=True)
    _, fixed_resident = _kv_parts(geom, int4_dt, par, offload=False)
    assert fixed_offload == pytest.approx(0.0)
    assert fixed_resident > 0.0


def test_minimax_m31_kv_dtype_vs_draft_kv_dtype_override() -> None:
    """Verify --kv-dtype keeps fp8 draft KV while --draft-kv-dtype overrides."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    dt_default = rf.dtypes_from_hf_config(main_cfg, draft_config=draft_cfg)
    assert dt_default.draft_kv_dtype == "fp8"
    assert dt_default.draft_kv_source == "arch_default"

    dt_kv_only = cli.resolve_dtypes_from_args(
        _dtype_args(kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE),
        main_cfg,
        chip=_TPU_CHIP,
        draft_config=draft_cfg,
    )
    eff_kv_only = draft_kv_dtypes(geom, dt_kv_only)
    assert eff_kv_only.kv_dtype == "fp8"
    assert eff_kv_only.kv == pytest.approx(FP8_BYTES)

    par_tp4 = rf.Parallel(tp=4, ep=4, moe="ep", kv_split=1)
    _, fixed_kv_only = _kv_parts(geom, dt_kv_only, par_tp4)
    expected_fp8_fixed = float(_DSPARK_LAYERS * _DSPARK_SWA * 2 * _HEAD_DIM) * FP8_BYTES
    assert fixed_kv_only == pytest.approx(expected_fp8_fixed)
    assert (
        rf.hbm_breakdown_per_core_bytes(
            geom,
            dt_kv_only,
            par_tp4,
            rf.SeqKvLayout(1, _KV_TEST_CONTEXT, include_mtp_kv=True),
            chip=_TPU_CHIP,
        ).kv
        - rf.hbm_breakdown_per_core_bytes(
            geom,
            dt_kv_only,
            par_tp4,
            rf.SeqKvLayout(1, _KV_TEST_CONTEXT, include_mtp_kv=False),
            chip=_TPU_CHIP,
        ).kv
    ) == pytest.approx(expected_fp8_fixed)

    dt_draft_override = cli.resolve_dtypes_from_args(
        _dtype_args(
            kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
            draft_kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        ),
        main_cfg,
        chip=_TPU_CHIP,
        draft_config=draft_cfg,
    )
    eff_override = draft_kv_dtypes(geom, dt_draft_override)
    assert eff_override.kv_dtype == INT4_PER_TOKEN_HEAD_KV_DTYPE
    assert eff_override.kv == pytest.approx(FP4_BYTES)

    _, fixed_draft_override = _kv_parts(geom, dt_draft_override, par_tp4)
    assert fixed_draft_override < fixed_kv_only


def test_minimax_m31_cli_inspect_with_companion_dspark_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify inspect with companion --draft-config reports DSpark metadata cleanly."""
    payload = _assert_tier0_inspect(
        capsys, "--draft-config", str(FIXTURES_DIR / _DRAFT_FIXTURE)
    )
    geom_dict = payload["geometry"]
    assert isinstance(geom_dict, dict)
    draft_dict = geom_dict["draft"]
    assert isinstance(draft_dict, dict)
    assert draft_dict["kind"] == "dspark"
    assert draft_dict["num_layers"] == _DSPARK_LAYERS
    assert draft_dict["draft_kv_dtype"] == "fp8"
    dtypes_dict = payload["dtypes"]
    assert isinstance(dtypes_dict, dict)
    assert dtypes_dict["w_mtp_dense"] == pytest.approx(MXFP8_BYTES)
    assert dtypes_dict["w_mtp_aux"] == pytest.approx(BF16_BYTES)
    assert dtypes_dict["w_mtp_expert"] == pytest.approx(MXFP8_BYTES)


def test_minimax_m31_msa_negative_local_init_block_and_all_zero_freq_fail() -> None:
    """Verify MSA sparse attention rejects negative blocks and all-zero freq."""
    for bad_sparse, match_key in (
        ({"sparse_local_block": -1, "sparse_init_block": 5}, "sparse_local_block"),
        ({"sparse_local_block": 5, "sparse_init_block": -1}, "sparse_init_block"),
    ):
        bad_cfg = override_locked_config(
            _MAIN_FIXTURE, {"text_config": {"sparse_attention_config": bad_sparse}}
        )
        with pytest.raises(ValueError, match=match_key):
            rf.from_hf_config(bad_cfg, model_ref=_HF_REPO)

    zero_freq = override_locked_config(
        _MAIN_FIXTURE,
        {
            "text_config": {
                "sparse_attention_config": {"sparse_attention_freq": [0] * _NUM_LAYERS}
            }
        },
    )
    with pytest.raises(ValueError, match="sparse_attention_freq"):
        rf.supports(zero_freq, model_ref=_HF_REPO)
    with pytest.raises(ValueError, match="sparse_attention_freq"):
        rf.from_hf_config(zero_freq, model_ref=_HF_REPO)

    pos_init_cfg = override_locked_config(
        _MAIN_FIXTURE,
        {
            "text_config": {
                "sparse_attention_config": {
                    "sparse_local_block": _ALT_LOCAL_BLOCK,
                    "sparse_init_block": _ALT_INIT_BLOCK,
                }
            }
        },
    )
    pos_init_geom = rf.from_hf_config(pos_init_cfg, model_ref=_HF_REPO)
    assert pos_init_geom.sparse_attn is not None
    assert pos_init_geom.sparse_attn.sparse_local_block == (
        _ALT_LOCAL_BLOCK + _ALT_INIT_BLOCK
    )


def test_minimax_m31_all_dense_dspark_routed_check_and_companion_aux_bf16() -> None:
    """Verify all-dense moe_layer_freq and companion DSpark bf16 aux handling."""
    main_cfg, draft_cfg = _load_mm31_configs()

    assert config_has_routed_experts(main_cfg) is True
    assert config_has_routed_experts(draft_cfg) is False

    dense_dt = cli.resolve_dtypes_from_args(
        _dtype_args(weight_dtype="bf16"), draft_cfg, chip=_TPU_CHIP
    )
    assert dense_dt.act == "a16"

    quant_main = override_locked_config(
        _MAIN_FIXTURE,
        {
            "quantization_config": {
                "quant_method": "mxfp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [1, 32],
                "quantize_aux": True,
                "quantize_lm_head": True,
                "ignored_layers": ["vision_tower", "multi_modal_projector"],
                "group_size": 16,
                "moe_quant_algo": "NVFP4",
                "moe_quant_format": "nvfp4-pack-quantized",
            }
        },
    )
    geom = rf.from_hf_config(quant_main, model_ref=_HF_REPO, draft_config=draft_cfg)
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    spec = rf.SpecShape(batch=4, context=1024, spec_k=_DSPARK_BLOCK_SIZE)

    draft_no_precision_key = {
        k: v
        for k, v in draft_cfg.items()
        if k not in ("dspark_aux_gemm_precision", "dspark_config")
    }
    if isinstance(draft_no_precision_key.get("text_config"), dict):
        draft_no_precision_key["text_config"] = {
            k: v
            for k, v in draft_no_precision_key["text_config"].items()
            if k not in ("dspark_aux_gemm_precision", "dspark_config")
        }
    draft_only_precision_key = {
        k: v for k, v in draft_cfg.items() if k != "quantization_config"
    }

    for companion in (draft_cfg, draft_no_precision_key, draft_only_precision_key):
        resolved = rf.dtypes_from_hf_config(
            quant_main, chip=_TPU_CHIP, draft_config=companion
        )
        assert resolved.w_aux == pytest.approx(MXFP8_BYTES)
        assert resolved.lm_head == pytest.approx(MXFP8_BYTES)
        assert resolved.w_mtp_aux == pytest.approx(BF16_BYTES)
        assert resolve_mtp_dtypes(resolved).w_aux == pytest.approx(BF16_BYTES)

        floor_res = rf.spec_cycle_floor(
            geom, _TPU_CHIP, par, spec, rf.FloorOptions(dtypes=resolved)
        )
        mod_map = {m.name: m for m in floor_res.modules}
        exp_fc_elems = float(
            _DSPARK_TARGET_LAYERS * _HIDDEN_SIZE * _HIDDEN_SIZE // par.tp
        )
        exp_markov_elems = float(2 * _VOCAB_SIZE * _DSPARK_MARKOV_RANK // par.tp)
        assert mod_map["draft_fc"].hbm_bytes == pytest.approx(exp_fc_elems * BF16_BYTES)
        assert mod_map["draft_markov"].hbm_bytes == pytest.approx(
            exp_markov_elems * BF16_BYTES
        )

    overridden = cli.resolve_dtypes_from_args(
        _dtype_args(aux_dtype="fp8"),
        quant_main,
        chip=_TPU_CHIP,
        draft_config=draft_cfg,
    )
    assert overridden.w_mtp_aux is None
    assert resolve_mtp_dtypes(overridden).w_aux == pytest.approx(FP8_BYTES)


def _strip_dspark_aux_precision(cfg: dict[str, object]) -> dict[str, object]:
    """Return a deep copy of a draft config without explicit aux precision keys."""
    stripped = copy.deepcopy(cfg)
    for key in ("dspark_aux_gemm_precision", "dspark_config"):
        stripped.pop(key, None)
    raw_text = stripped.get("text_config")
    if isinstance(raw_text, dict):
        for key in ("dspark_aux_gemm_precision", "dspark_config"):
            raw_text.pop(key, None)
    return stripped


def test_minimax_m31_dspark_aux_precision_and_ignored_tokens() -> None:
    """Verify dspark_aux_gemm_precision override and DSpark ignored_layers tokens."""
    main_cfg, draft_cfg = _load_mm31_configs()
    draft_with_prec = copy.deepcopy(draft_cfg)
    qcfg = draft_with_prec["quantization_config"]
    assert isinstance(qcfg, dict)
    qcfg["quantize_aux"] = True
    qcfg["ignored_layers"] = []
    dt_prec = rf.dtypes_from_hf_config(
        main_cfg, chip=_TPU_CHIP, draft_config=draft_with_prec
    )
    assert dt_prec.w_mtp_aux == pytest.approx(BF16_BYTES)
    assert dt_prec.w_mtp_aux_dtype == "bf16"

    draft_no_prec = _strip_dspark_aux_precision(draft_with_prec)
    dt_no_prec = rf.dtypes_from_hf_config(
        main_cfg, chip=_TPU_CHIP, draft_config=draft_no_prec
    )
    assert dt_no_prec.w_mtp_aux == pytest.approx(MXFP8_BYTES)

    qcfg_no_prec = draft_no_prec["quantization_config"]
    assert isinstance(qcfg_no_prec, dict)
    qcfg_no_prec.pop("quantize_aux", None)
    qcfg_no_prec["ignored_layers"] = ["vision_tower"]
    assert rf.dtypes_from_hf_config(
        main_cfg, chip=_TPU_CHIP, draft_config=draft_no_prec
    ).w_mtp_aux == pytest.approx(MXFP8_BYTES)

    for entry in (
        "language_model.model.dspark.fc",
        "language_model.model.markov_head.markov_w1",
        "language_model.model.confidence_head.proj",
    ):
        qcfg_no_prec["ignored_layers"] = [entry]
        assert rf.dtypes_from_hf_config(
            main_cfg, chip=_TPU_CHIP, draft_config=draft_no_prec
        ).w_mtp_aux == pytest.approx(BF16_BYTES)


def test_minimax_m31_msa_budget_cap_and_indexer_flops() -> None:
    """Verify MSA decode KV read caps at 2176 tokens and indexer FLOPs scale past it."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    int4_dt = _int4_kv_dtypes(main_cfg)
    par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=_SPEC_KV_SPLIT)

    def _gqa(ctx: int) -> rf.ModuleCost:
        """Return the GQA ModuleCost for a single-sequence decode step at ctx."""
        return modules_by_name(
            geom,
            par,
            rf.StepShape(batch=1, rows_per_seq=1, context=ctx),
            int4_dt,
            chip=_TPU_CHIP,
        )["gqa"]

    gqa_below = _gqa(_MSA_ATTENDED_BUDGET - 1)
    gqa_budget = _gqa(_MSA_ATTENDED_BUDGET)
    gqa_past = _gqa(_MSA_ATTENDED_BUDGET + 1)
    gqa_over = _gqa(_MSA_OVER_BUDGET_CTX)

    assert gqa_over.bf16_flops == pytest.approx(gqa_budget.bf16_flops)
    total_kv_per_layer = kv_bytes_per_token_per_layer(
        geom, int4_dt, par, "gqa", physical=True, chip=_TPU_CHIP
    )
    main_kv_per_layer = (
        (gqa_budget.hbm_bytes - gqa_below.hbm_bytes)
        * float(_SPEC_KV_SPLIT)
        / float(_NUM_LAYERS)
    )
    index_kv_per_layer = total_kv_per_layer - main_kv_per_layer
    assert index_kv_per_layer > 0.0
    extra_tokens = _MSA_OVER_BUDGET_CTX - (_MSA_ATTENDED_BUDGET + 1)
    assert (gqa_over.hbm_bytes - gqa_past.hbm_bytes) == pytest.approx(
        float(extra_tokens * _NUM_LAYERS) * index_kv_per_layer / float(_SPEC_KV_SPLIT)
    )
    assert (gqa_over.fp8_flops - gqa_past.fp8_flops) == pytest.approx(
        float(extra_tokens)
        / float(_SPEC_KV_SPLIT)
        * MATMUL_FLOP_PER_MAC
        * float(_INDEX_HEADS * _INDEX_DIM * _NUM_LAYERS)
    )


def test_minimax_m31_dspark_spec_k_invariance_and_single_row_lm_head() -> None:
    """Verify DSpark draft weights stay 1x across spec_k and verify LM head is 1 row."""
    main_cfg, draft_cfg = _load_mm31_configs()
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    assert geom.draft is not None
    dt_full = replace(
        rf.dtypes_from_hf_config(main_cfg, draft_config=draft_cfg),
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )
    opts = rf.FloorOptions(dtypes=dt_full, topology=rf.TOPOLOGIES["2x2x1"])
    par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=_SPEC_KV_SPLIT)

    mods_k1 = {
        m.name: m
        for m in rf.spec_cycle_floor(
            geom,
            _TPU_CHIP,
            par,
            rf.SpecShape(batch=_SPEC_TEST_BATCH, context=_SPEC_TEST_CONTEXT, spec_k=1),
            opts,
        ).modules
    }
    mods_k7 = {
        m.name: m
        for m in rf.spec_cycle_floor(
            geom,
            _TPU_CHIP,
            par,
            rf.SpecShape(
                batch=_SPEC_TEST_BATCH,
                context=_SPEC_TEST_CONTEXT,
                spec_k=_DSPARK_BLOCK_SIZE,
            ),
            opts,
        ).modules
    }
    assert mods_k7["draft_swa"].hbm_bytes == pytest.approx(
        mods_k1["draft_swa"].hbm_bytes
    )
    assert mods_k7["draft_mlp"].hbm_bytes == pytest.approx(
        mods_k1["draft_mlp"].hbm_bytes
    )

    geom_full_lm = replace(
        geom, draft=replace(geom.draft, single_row_lm_head_verify=False)
    )
    lm_full = next(
        m
        for m in rf.spec_cycle_floor(
            geom_full_lm,
            _TPU_CHIP,
            par,
            rf.SpecShape(
                batch=_SPEC_TEST_BATCH,
                context=_SPEC_TEST_CONTEXT,
                spec_k=_DSPARK_BLOCK_SIZE,
            ),
            opts,
        ).modules
        if m.name == "lm_head"
    )
    assert lm_full.bf16_flops == pytest.approx(
        float(_DSPARK_BLOCK_SIZE + 1) * mods_k7["lm_head"].bf16_flops
    )


def test_audit_hf_config_vlm_top_level_sparse_attention_fallback() -> None:
    """Verify VLM top-level sparse_attention_config fallback inspects nested keys."""
    vlm_cfg = load_locked_config(_MAIN_FIXTURE)
    text_cfg = vlm_cfg["text_config"]
    assert isinstance(text_cfg, dict)
    top_sparse = text_cfg.pop("sparse_attention_config")
    assert isinstance(top_sparse, dict)
    vlm_cfg["sparse_attention_config"] = top_sparse

    clean_audit = audit_hf_config(vlm_cfg, model_ref=_HF_REPO)
    assert clean_audit.onboarding_tier == "tier1_config_needed"
    assert clean_audit.unmapped_structural_keys == ("sparse_attention_config",)

    bad_cfg = copy.deepcopy(vlm_cfg)
    bad_sparse = bad_cfg["sparse_attention_config"]
    assert isinstance(bad_sparse, dict)
    bad_sparse["novel_top_sparse_key"] = 7
    bad_audit = audit_hf_config(bad_cfg, model_ref=_HF_REPO)
    assert bad_audit.onboarding_tier == "tier1_config_needed"
    assert "sparse_attention_config.novel_top_sparse_key" in (
        bad_audit.unmapped_structural_keys
    )


def test_minimax_m3_vl_text_alias_rejected() -> None:
    """Verify the omitted minimax_m3_vl_text model_type alias is rejected."""
    vlm_cfg = load_locked_config(_MAIN_FIXTURE)
    vlm_cfg["model_type"] = "minimax_m3_vl_text"
    with pytest.raises(rf.UnsupportedArchitectureError, match="minimax_m3_vl_text"):
        rf.from_hf_config(vlm_cfg)

    nested_cfg = load_locked_config(_MAIN_FIXTURE)
    nested_cfg.pop("model_type", None)
    text_cfg = nested_cfg["text_config"]
    assert isinstance(text_cfg, dict)
    text_cfg["model_type"] = "minimax_m3_vl_text"
    with pytest.raises(rf.UnsupportedArchitectureError, match="minimax_m3_vl_text"):
        rf.from_hf_config(nested_cfg)

    flat_cfg: dict[str, object] = {
        "model_type": "minimax_m3_vl_text",
        "architectures": ["MiniMaxM3SparseForCausalLM"],
    }
    with pytest.raises(rf.UnsupportedArchitectureError, match="minimax_m3_vl_text"):
        rf.from_hf_config(flat_cfg)
