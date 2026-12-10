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


def _load_mm31_configs() -> tuple[dict[str, object], dict[str, object]]:
    """Load authentic MiniMax-M3.1-Flash target and companion draft JSON configs."""
    main_cfg = load_locked_config(_MAIN_FIXTURE)
    draft_cfg = load_locked_draft_config(_MAIN_FIXTURE)
    assert draft_cfg is not None
    return main_cfg, draft_cfg


def _assert_trunk_oracle(
    trunk_geom: rf.ModelGeometry,
    chip: rf.ChipSpec,
) -> float:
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
    assert (exp_routed_ffn * NVFP4_BYTES) / UNIT_GIBI == pytest.approx(
        _EXPECTED_ROUTED_NVFP4_GIB
    )
    trunk_unit_hbm = rf.hbm_breakdown_per_core_bytes(
        trunk_geom, UNIT_DTYPES, UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=chip
    )
    assert abs(trunk_params.total_params - trunk_unit_hbm.weights) <= UNIT_BYTE_TOL
    return exp_trunk_total


def _assert_dspark_oracle(
    full_geom: rf.ModelGeometry,
    chip: rf.ChipSpec,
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
    assert (exp_dspark_fc * BF16_BYTES) / BIN_MEBI == pytest.approx(
        _EXPECTED_DSPARK_FC_MIB
    )

    full_params = rf.param_counts(full_geom)
    assert full_params.mtp == pytest.approx(exp_dspark_total)
    assert full_params.total_params == pytest.approx(exp_trunk_total + exp_dspark_total)
    full_unit_hbm = rf.hbm_breakdown_per_core_bytes(
        full_geom, UNIT_DTYPES, UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=chip
    )
    assert abs(full_params.total_params - full_unit_hbm.weights) <= UNIT_BYTE_TOL


def test_minimax_m31_flash_oracle_and_dspark_conservation() -> None:
    """Verify exact MiniMax-M3.1-Flash param, audit, dtype, and DSpark oracles."""
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]

    identity = rf.resolve_model_identity(main_cfg, model_ref=_HF_REPO)
    assert identity.canonical_id == "minimax_m3_vl"
    assert identity.hf_repo == _HF_REPO

    audit = audit_hf_config(main_cfg, model_ref=_HF_REPO)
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
    exp_trunk_total = _assert_trunk_oracle(trunk_geom, chip)
    full_geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    _assert_dspark_oracle(full_geom, chip, exp_trunk_total)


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
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    dtypes = rf.dtypes_from_hf_config(main_cfg)
    fp8_dt = replace(dtypes, kv=FP8_BYTES, kv_dtype="fp8", kv_source="flag")
    int4_dt = replace(
        dtypes,
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )
    par = rf.Parallel(tp=tp, kv_split=kv_split)
    assert kv_bytes_per_token_per_layer(
        geom, fp8_dt, par, "gqa", physical=True, chip=chip
    ) == pytest.approx(exp_fp8_bytes)
    assert kv_bytes_per_token_per_layer(
        geom, int4_dt, par, "gqa", physical=True, chip=chip
    ) == pytest.approx(exp_int4_bytes)


@pytest.mark.parametrize("kv_split", [1, 2, 4, 8])
def test_minimax_m31_dspark_spec_cycle_floor_by_kv_split(kv_split: int) -> None:
    """Verify TP8 with DCP=1/2/4/8 DSpark spec cycles evaluate with bound <= est."""
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]
    topology = rf.TOPOLOGIES["2x2x1"]
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    int4_dt = replace(
        rf.dtypes_from_hf_config(main_cfg),
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )
    spec = rf.SpecShape(batch=16, context=65536, spec_k=_DSPARK_BLOCK_SIZE)
    opts = rf.FloorOptions(dtypes=int4_dt, topology=topology)
    par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=kv_split)
    floor_res = rf.spec_cycle_floor(geom, chip, par, spec, opts)
    assert floor_res.hard_floor_s > 0.0
    assert floor_res.hard_floor_s <= floor_res.serial_estimate_s + _BOUND_EPS


def test_minimax_m31_dcp4_dcp8_dspark_offload_and_solver() -> None:
    """Verify offload KV skip and TP8xDCP2/4/8 layout enumeration on 2x2x1."""
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    int4_dt = replace(
        rf.dtypes_from_hf_config(main_cfg),
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )

    # Active SWA draft KV remains in HBM under offload; host skip applies to linear KV.
    par_dcp4 = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=4)
    bd_no_offload = rf.hbm_breakdown_per_core_bytes(
        geom,
        int4_dt,
        par_dcp4,
        rf.SeqKvLayout(8, _KV_TEST_CONTEXT, kv_offload_enabled=False),
        chip=chip,
    )
    bd_offload = rf.hbm_breakdown_per_core_bytes(
        geom,
        int4_dt,
        par_dcp4,
        rf.SeqKvLayout(8, _KV_TEST_CONTEXT, kv_offload_enabled=True),
        chip=chip,
    )
    assert bd_no_offload.kv == pytest.approx(bd_offload.kv)
    assert geom.draft is not None
    lin_draft_geom = replace(
        geom,
        draft=replace(geom.draft, layer_kind="full_attention", sliding_window=0),
    )
    lin_off, _ = rf.kv_bytes_per_core_parts(
        lin_draft_geom,
        int4_dt,
        par_dcp4,
        _KV_TEST_CONTEXT,
        chip=chip,
        include_mtp_kv=True,
        kv_offload_enabled=True,
    )
    lin_no_off, _ = rf.kv_bytes_per_core_parts(
        lin_draft_geom,
        int4_dt,
        par_dcp4,
        _KV_TEST_CONTEXT,
        chip=chip,
        include_mtp_kv=True,
        kv_offload_enabled=False,
    )
    assert lin_off < lin_no_off

    # Solver enumerates TP8xDCP4 and TP8xDCP8 layouts cleanly on 2x2x1.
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
        chip,
        scenario,
        rf.SolveOptions(
            mode="mixed",
            max_chips=4,
            decode_topology="2x2x1",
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

    int4_dt = replace(
        rf.dtypes_from_hf_config(main_cfg),
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )
    assert_pp_stage_weight_conservation(
        geom,
        [stage0, stage1],
        int4_dt,
        rf.Parallel(tp=8, ep=8, pp=2, moe="ep", kv_split=4),
        rf.SeqKvLayout(1, _KV_TEST_CONTEXT, physical_kv_layout=True),
        chip=rf.CHIPS["tpu7x"],
    )

    payload = run_cli_json(
        capsys,
        ["inspect", "--config", str(FIXTURES_DIR / _MAIN_FIXTURE)],
    )
    assert isinstance(payload, dict)
    assert payload["onboarding_tier"] == "tier0_ready"
    assert payload["canonical_id"] == "minimax_m3_vl"
    assert payload["unmapped_structural_keys"] == []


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

    # Main --kv-dtype preserves MiniMax fp8 draft KV; --draft-kv-dtype overrides.
    def _explain_draft_swa_hbm(
        flag: str | None = None, value: str | None = None
    ) -> float:
        """Return draft_swa HBM bytes from CLI explain with optional KV flag."""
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
        ]
        if flag is not None and value is not None:
            argv.extend([flag, value])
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
    norm_draft = {**draft_cfg, "draft_kv_dtype": " FP8 "}
    norm_geom = rf.from_hf_config(main_cfg, draft_config=norm_draft)
    assert norm_geom.draft is not None
    assert norm_geom.draft.draft_kv_dtype == "fp8"

    floor_res = rf.spec_cycle_floor(
        norm_geom,
        rf.CHIPS["tpu7x"],
        rf.Parallel(tp=8, ep=8, moe="ep", kv_split=4),
        rf.SpecShape(batch=4, context=_KV_TEST_CONTEXT, spec_k=_DSPARK_BLOCK_SIZE),
        rf.FloorOptions(dtypes=rf.dtypes_from_hf_config(main_cfg)),
    )
    assert floor_res.hard_floor_s > 0.0

    blank_draft = {**draft_cfg, "draft_kv_dtype": "  "}
    blank_geom = rf.from_hf_config(main_cfg, draft_config=blank_draft)
    assert blank_geom.draft is not None
    assert blank_geom.draft.draft_kv_dtype == ""

    bad_draft = {**draft_cfg, "draft_kv_dtype": "fp99"}
    with pytest.raises(ValueError, match="draft_kv_dtype"):
        rf.from_hf_config(main_cfg, draft_config=bad_draft)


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
    base_cfg = load_locked_config(_MAIN_FIXTURE)
    text_cfg = dict(base_cfg["text_config"])

    # 1. sparse_disable_index_value with 0 (index values stored) fails closed.
    bad_idx_val = dict(text_cfg["sparse_attention_config"])
    bad_idx_val["sparse_disable_index_value"] = [0] + [1] * (_NUM_LAYERS - 1)
    with pytest.raises(rf.UnsupportedArchitectureError, match="sparse_disable_index"):
        rf.from_hf_config(
            {
                **base_cfg,
                "text_config": {**text_cfg, "sparse_attention_config": bad_idx_val},
            }
        )

    # 2. Unknown sparse_score_type fails closed.
    bad_score = dict(text_cfg["sparse_attention_config"])
    bad_score["sparse_score_type"] = "unsupported_kernel_score"
    with pytest.raises(rf.UnsupportedArchitectureError, match="sparse_score_type"):
        rf.from_hf_config(
            {
                **base_cfg,
                "text_config": {**text_cfg, "sparse_attention_config": bad_score},
            }
        )

    # 3. Positive num_reward_heads at root fails closed (0 passes).
    with pytest.raises(rf.UnsupportedArchitectureError, match="num_reward_heads"):
        rf.from_hf_config({**base_cfg, "num_reward_heads": 2})

    # 4. Conflicting attn_output_gate vs attention_output_gate aliases fail closed.
    conflict_text = {
        **text_cfg,
        "attn_output_gate": True,
        "attention_output_gate": False,
    }
    with pytest.raises(ValueError, match="Conflicting"):
        rf.from_hf_config({**base_cfg, "text_config": conflict_text})


def test_minimax_m31_hybrid_mxfp8_dense_and_nvfp4_routed_subchannel_scaling() -> None:
    """Verify MXFP8 dense keeps block scaling while unpacked NVFP4 routed skips it."""
    main_cfg = load_locked_config(_MAIN_FIXTURE)
    geom_blk32 = rf.from_hf_config(main_cfg, model_ref=_HF_REPO)
    geom_blk1 = replace(geom_blk32, weight_block_size=(1, 1))
    dtypes = rf.dtypes_from_hf_config(main_cfg)
    assert dtypes.w_dense_dtype == "mxfp8"
    assert dtypes.w_expert_dtype == "nvfp4"

    tpu_chip = rf.CHIPS["tpu7x"]
    native_fp4_chip = replace(tpu_chip, fp4_flops=tpu_chip.fp8_flops)
    parallel = rf.Parallel(tp=8, ep=8, moe="ep")
    shape = rf.StepShape(batch=1, rows_per_seq=1, context=1024)

    mods_tpu_blk32 = {
        m.name: m
        for m in rf.pass_costs(geom_blk32, parallel, shape, dtypes, chip=tpu_chip)
    }
    mods_tpu_blk1 = {
        m.name: m
        for m in rf.pass_costs(geom_blk1, parallel, shape, dtypes, chip=tpu_chip)
    }
    assert mods_tpu_blk32["gqa"].vector_flops > mods_tpu_blk1["gqa"].vector_flops
    assert mods_tpu_blk32["mlp"].vector_flops > mods_tpu_blk1["mlp"].vector_flops

    routed_blk32 = replace(geom_blk32, shared_inter=0)
    routed_blk1 = replace(geom_blk1, shared_inter=0)
    routed_tpu_blk32 = {
        m.name: m
        for m in rf.pass_costs(routed_blk32, parallel, shape, dtypes, chip=tpu_chip)
    }
    routed_tpu_blk1 = {
        m.name: m
        for m in rf.pass_costs(routed_blk1, parallel, shape, dtypes, chip=tpu_chip)
    }
    assert routed_tpu_blk32["moe"].vector_flops == pytest.approx(
        routed_tpu_blk1["moe"].vector_flops
    )
    assert routed_tpu_blk32["moe"].strict_vector_flops == pytest.approx(
        routed_tpu_blk1["moe"].strict_vector_flops
    )

    routed_native_blk32 = {
        m.name: m
        for m in rf.pass_costs(
            routed_blk32, parallel, shape, dtypes, chip=native_fp4_chip
        )
    }
    routed_native_blk1 = {
        m.name: m
        for m in rf.pass_costs(
            routed_blk1, parallel, shape, dtypes, chip=native_fp4_chip
        )
    }
    assert (
        routed_native_blk32["moe"].vector_flops > routed_native_blk1["moe"].vector_flops
    )


def test_minimax_m31_skip_draft_kv_on_offload_zero_fixed() -> None:
    """Verify skip_draft_kv_on_offload zeroes fixed draft SWA KV on offload (U-30)."""
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    assert geom.draft is not None
    assert geom.draft.skip_draft_kv_on_offload is True

    dtypes = rf.dtypes_from_hf_config(main_cfg, chip=chip, draft_config=draft_cfg)
    int4_dt = replace(
        dtypes,
        kv=FP4_BYTES,
        kv_dtype=INT4_PER_TOKEN_HEAD_KV_DTYPE,
        kv_source="flag",
    )
    par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=4)

    _, fixed_offload = rf.kv_bytes_per_core_parts(
        geom,
        int4_dt,
        par,
        _KV_TEST_CONTEXT,
        chip=chip,
        include_mtp_kv=True,
        kv_offload_enabled=True,
    )
    _, fixed_resident = rf.kv_bytes_per_core_parts(
        geom,
        int4_dt,
        par,
        _KV_TEST_CONTEXT,
        chip=chip,
        include_mtp_kv=True,
        kv_offload_enabled=False,
    )
    assert fixed_offload == pytest.approx(0.0)
    assert fixed_resident > 0.0


def test_minimax_m31_kv_dtype_vs_draft_kv_dtype_override() -> None:
    """Verify --kv-dtype keeps fp8 draft KV while --draft-kv-dtype overrides."""
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]
    geom = rf.from_hf_config(main_cfg, model_ref=_HF_REPO, draft_config=draft_cfg)
    parser = cli.build_parser()

    kv_args = parser.parse_args(
        [
            "plan",
            "--config",
            _MAIN_FIXTURE,
            "--tp",
            "8",
            "--kv-dtype",
            INT4_PER_TOKEN_HEAD_KV_DTYPE,
        ]
    )
    dt_kv_only = cli.resolve_dtypes_from_args(
        kv_args, main_cfg, chip=chip, geometry=geom, draft_config=draft_cfg
    )
    eff_kv_only = draft_kv_dtypes(geom, dt_kv_only)
    assert eff_kv_only.kv_dtype == "fp8"
    assert eff_kv_only.kv == pytest.approx(FP8_BYTES)

    par_tp4 = rf.Parallel(tp=4, ep=4, moe="ep", kv_split=1)
    _, fixed_kv_only = rf.kv_bytes_per_core_parts(
        geom, dt_kv_only, par_tp4, _KV_TEST_CONTEXT, chip=chip, include_mtp_kv=True
    )
    expected_fp8_fixed = float(_DSPARK_LAYERS * _DSPARK_SWA * 2 * _HEAD_DIM) * FP8_BYTES
    assert expected_fp8_fixed == pytest.approx(5242880.0)
    assert fixed_kv_only == pytest.approx(expected_fp8_fixed)

    both_args = parser.parse_args(
        [
            "plan",
            "--config",
            _MAIN_FIXTURE,
            "--tp",
            "8",
            "--kv-dtype",
            INT4_PER_TOKEN_HEAD_KV_DTYPE,
            "--draft-kv-dtype",
            INT4_PER_TOKEN_HEAD_KV_DTYPE,
        ]
    )
    dt_draft_override = cli.resolve_dtypes_from_args(
        both_args, main_cfg, chip=chip, geometry=geom, draft_config=draft_cfg
    )
    eff_override = draft_kv_dtypes(geom, dt_draft_override)
    assert eff_override.kv_dtype == INT4_PER_TOKEN_HEAD_KV_DTYPE
    assert eff_override.kv == pytest.approx(FP4_BYTES)

    _, fixed_draft_override = rf.kv_bytes_per_core_parts(
        geom,
        dt_draft_override,
        par_tp4,
        _KV_TEST_CONTEXT,
        chip=chip,
        include_mtp_kv=True,
    )
    assert fixed_draft_override < fixed_kv_only


def test_minimax_m31_cli_inspect_with_companion_dspark_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify inspect with companion --draft-config reports DSpark metadata cleanly."""
    payload = run_cli_json(
        capsys,
        [
            "inspect",
            "--config",
            str(FIXTURES_DIR / _MAIN_FIXTURE),
            "--draft-config",
            str(FIXTURES_DIR / _DRAFT_FIXTURE),
        ],
    )
    assert isinstance(payload, dict)
    assert payload["onboarding_tier"] == "tier0_ready"
    assert payload["canonical_id"] == "minimax_m3_vl"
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
    neg_local = override_locked_config(
        _MAIN_FIXTURE,
        {
            "text_config": {
                "sparse_attention_config": {
                    "sparse_local_block": -1,
                    "sparse_init_block": 5,
                }
            }
        },
    )
    with pytest.raises(ValueError, match="sparse_local_block"):
        rf.from_hf_config(neg_local, model_ref=_HF_REPO)

    neg_init = override_locked_config(
        _MAIN_FIXTURE,
        {
            "text_config": {
                "sparse_attention_config": {
                    "sparse_local_block": 5,
                    "sparse_init_block": -1,
                }
            }
        },
    )
    with pytest.raises(ValueError, match="sparse_init_block"):
        rf.from_hf_config(neg_init, model_ref=_HF_REPO)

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


def test_minimax_m31_all_dense_dspark_routed_check_and_companion_aux_bf16() -> None:
    """Verify all-dense moe_layer_freq and companion DSpark bf16 aux handling."""
    main_cfg, draft_cfg = _load_mm31_configs()
    chip = rf.CHIPS["tpu7x"]

    assert config_has_routed_experts(main_cfg) is True
    assert config_has_routed_experts(draft_cfg) is False

    parser = cli.build_parser()
    bf16_args = parser.parse_args(
        ["plan", "--config", _DRAFT_FIXTURE, "--tp", "8", "--weight-dtype", "bf16"]
    )
    dense_dt = cli.resolve_dtypes_from_args(bf16_args, draft_cfg, chip=chip)
    assert dense_dt.act == "a16"

    # When main config quantizes aux and lm_head, companion draft declarations keep
    # DSpark aux/fc/markov/confidence at bf16.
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
            quant_main, chip=chip, draft_config=companion
        )
        assert resolved.w_aux == pytest.approx(MXFP8_BYTES)
        assert resolved.lm_head == pytest.approx(MXFP8_BYTES)
        assert resolved.w_mtp_aux == pytest.approx(BF16_BYTES)
        assert resolve_mtp_dtypes(resolved).w_aux == pytest.approx(BF16_BYTES)

        floor_res = rf.spec_cycle_floor(
            geom, chip, par, spec, rf.FloorOptions(dtypes=resolved)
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

    # Explicit CLI --aux-dtype overrides companion draft bf16 aux back to fp8.
    aux_fp8_args = parser.parse_args(
        ["plan", "--config", _MAIN_FIXTURE, "--tp", "8", "--aux-dtype", "fp8"]
    )
    overridden = cli.resolve_dtypes_from_args(
        aux_fp8_args, quant_main, chip=chip, geometry=geom, draft_config=draft_cfg
    )
    assert overridden.w_mtp_aux is None
    assert resolve_mtp_dtypes(overridden).w_aux == pytest.approx(FP8_BYTES)
