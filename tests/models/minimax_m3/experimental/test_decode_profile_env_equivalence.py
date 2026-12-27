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
"""The decode profiles agentx-disagg-decode-{s18c2,ddp3} resolve to exactly
the knob values the decode (D) tree read from its recipes' TPU_MINIMAX_M3_*
environment (fixtures/decode_recipe_envs.json), parsed as the D tree parsed
them; every other knob is at the D tree's default or at the value of code the
D tree ran unconditionally."""

import json
from pathlib import Path

import pytest

from tests.models.minimax_m3.experimental.test_plan import _config
from vllm_torchtpu.models.minimax_m3.experimental import plan, profiles
from vllm_torchtpu.models.minimax_m3.experimental.variants import KNOBS

_FIXTURE = Path(__file__).parent / "fixtures" / "decode_recipe_envs.json"
_ENVS = json.loads(_FIXTURE.read_text())
_PREFIX = plan.LEGACY_ENV_PREFIX

# (profile, env set, DCP of the recipe)
_CASES = [
    ("agentx-disagg-decode-s18c2", "s18c2", 8),
    ("agentx-disagg-decode-ddp3", "ddp3", 1),
]

# D-tree env name (without the prefix) -> (knob slot, D parsing):
# bool / int / nonneg_int / nonneg_float / str / choice = the D envs.py
# parser of that kind; float = a direct float() read; raw = the text as
# given (os.getenv, or a direct read whose reader parses the text the same
# way in both trees); fused_comms = DCP_FUSED_COMMS spans ("" for "none");
# sp_qrs = bool that refused on without a payload.
_ENV_SLOTS: dict[str, tuple[str, str]] = {
    "COMBINE_RS": ("combine_rs", "bool"),
    "DCP_CANDIDATES_SLOTS": ("dcp_candidates_slots", "nonneg_int"),
    "DCP_EXCHANGE_ASYNC": ("dcp_exchange_async", "bool"),
    "DCP_EXCHANGE_SC": ("dcp_exchange_sc", "str"),
    "DCP_EXCHANGE_SCALES": ("dcp_exchange_scales", "bool"),
    "DCP_FUSED_COMMS": ("dcp_fused_comms", "fused_comms"),
    "DCP_HEADS_MERGE_A2A_MAX_TOKENS": ("dcp_heads_merge_a2a_max_tokens", "nonneg_int"),
    "DCP_HEADS_MERGE_RH_I8_MIN_TOKENS": (
        "dcp_heads_merge_rh_i8_min_tokens",
        "nonneg_int",
    ),
    "DCP_HP_DECODE_MERGE_A2A": ("dcp_hp_decode_merge_a2a", "bool"),
    "DCP_HP_PREFILL_CONFIG": ("dcp_hp_prefill_config", "str"),
    "DCP_HP_ROUND_FACTOR": ("dcp_hp_round_factor", "nonneg_int"),
    "DCP_HP_ROW_SPLIT": ("dcp_hp_row_split", "bool"),
    "DCP_MERGE_LANE_SELECT": ("dcp_merge_lane_select", "bool"),
    "DECODE_GLUE_K25": ("decode_glue_k25", "raw"),
    "DSPARK_CONTEXT_KV_CAT": ("dspark_context_kv_cat", "bool"),
    "DSPARK_ONE_KV_WRITE": ("dspark_one_kv_write", "bool"),
    "DSPARK_VP_Q": ("dspark_vp_q", "bool"),
    "FP8_SPLIT_BF16": ("fp8_split_bf16", "bool"),
    "FP8_SPLIT_MAX_ROWS": ("fp8_split_max_rows", "nonneg_int"),
    "FP8_SPLIT_VMEM_LINEARS": ("fp8_split_vmem_linears", "str"),
    "FP8_WIDEN_LINEARS": ("fp8_widen_linears", "str"),
    "FUSED_RESIDUAL_AR": ("fused_residual_ar", "int"),
    "FUSED_RESIDUAL_AR_RH_EPILOGUE": ("fused_residual_ar_rh_epilogue", "bool"),
    "HP_EXCHANGE_OVERLAP_INDEXER": ("hp_exchange_overlap_indexer", "bool"),
    "INDEXER_COL_LOOKUP": ("indexer_col_lookup", "bool"),
    "INDEXER_DECODE_K21": ("indexer_decode_k21", "str"),
    "INDEXER_DECODE_OPT": ("indexer_decode_opt", "str"),
    "INDEXER_K20": ("indexer_k20", "str"),
    "INDEXER_LARGE_PAGES_PER_STEP": ("indexer_large_pages_per_step", "raw"),
    "INDEXER_PREFILL_OPT": ("indexer_prefill_opt", "str"),
    "INDEXER_V2": ("indexer_v2", "raw"),
    "INDEX_FOLD_OPT": ("index_fold_opt", "raw"),
    "KV4_INDEXER_LARGE_BLOCK_Q": ("kv4_indexer_large_block_q", "nonneg_int"),
    "KV4_SHARED_SCALES": ("kv4_shared_scales", "bool"),
    "MOE_FOLD_DENSE_PERMUTE": ("moe_fold_dense_permute", "bool"),
    "MSA_DECODE_ONE_CALL": ("msa_decode_one_call", "raw"),
    "MSA_DECODE_OPT": ("msa_decode_opt", "raw"),
    "MSA_DECODE_QK8_MIN_TOKENS": ("msa_decode_qk8_min_tokens", "nonneg_int"),
    "MSA_DECODE_WORK_LIST_KERNEL": ("msa_decode_work_list_kernel", "raw"),
    "MSA_INDEX_REUSE_DECODE": ("msa_index_reuse_decode", "str"),
    "MSA_MAX_FREE": ("msa_max_free", "bool"),
    "MSA_MAX_FREE_BOUND": ("msa_max_free_bound", "float"),
    "MSA_MXU_MASK": ("msa_mxu_mask", "bool"),
    "MSA_PAGE_CACHE_SORT": ("msa_page_cache_sort", "str"),
    "MSA_PREFILL_BLOCK_Q": ("msa_prefill_block_q", "raw"),
    "MSA_PREFILL_K1": ("msa_prefill_k1", "raw"),
    "MSA_PREFILL_K16": ("msa_prefill_k16", "raw"),
    "MSA_PREFILL_K19": ("msa_prefill_k19", "raw"),
    "MSA_PREFILL_K23": ("msa_prefill_k23", "raw"),
    "MSA_PREFILL_PAGES_PER_STEP": ("msa_prefill_pages_per_step", "raw"),
    "MSA_PREFILL_PAGE_CACHE": ("msa_prefill_page_cache", "raw"),
    "MSA_PREFILL_PAGE_CACHE_TILE_PAGES": ("msa_prefill_page_cache_tile_pages", "raw"),
    "MSA_PREFILL_PAIRS": ("msa_prefill_pairs", "nonneg_float"),
    "MSA_PREFILL_PRECISION": ("msa_prefill_precision", "str"),
    "MSA_PREFILL_WIDTHS": ("msa_prefill_widths", "raw"),
    "MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": (
        "msa_write_runs_in_kernel_max_tokens",
        "nonneg_int",
    ),
    "NORM_WEIGHT_HOIST": ("norm_weight_hoist", "bool"),
    "PT16": ("pt16", "bool"),
    "SHARED_IN_COMBINE": ("shared_in_combine", "bool"),
    "SHARED_IN_COMBINE_MIN_TOKENS": ("shared_in_combine_min_tokens", "nonneg_int"),
    "SPEC_VERIFY_BONUS_ROWS": ("spec_verify_bonus_rows", "bool"),
    "SP_A2A_E4M3": ("sp_a2a_e4m3", "bool"),
    "SP_A2A_OPROJ": ("sp_a2a_oproj", "choice"),
    "SP_E4M3_QKV": ("sp_e4m3_qkv", "bool"),
    "SP_E4M3_SHARED": ("sp_e4m3_shared", "bool"),
    "SP_FP4_GATHER": ("sp_fp4_gather", "bool"),
    "SP_FP8_ATTN_GATHER": ("sp_fp8_attn_gather", "bool"),
    "SP_FP8_GATHER": ("sp_fp8_gather", "bool"),
    "SP_FUSED_NORM": ("sp_fused_norm", "bool"),
    "SP_MIN_TOKENS": ("sp_min_tokens", "nonneg_int"),
    "SP_MODE": ("sp_mode", "choice"),
    "SP_QRS": ("sp_qrs", "sp_qrs"),
    "SP_QRS_MIN_TOKENS": ("sp_qrs_min_tokens", "nonneg_int"),
    "SP_QRS_PARTS": ("sp_qrs_parts", "nonneg_int"),
    "SP_QUANT_PALLAS": ("sp_quant_pallas", "choice"),
    "TP_AR_SMALL_PATH": ("tp_ar_small_path", "choice"),
    "STAGING_FUSED_UNPACK": ("staging_fused_unpack", "bool"),
}

# TPU_MINIMAX_M3_* names the D recipes set that the D source never read
# (log-only or dead): name -> reason. Empty: every recipe key is a knob.
_NOT_READ_IN_D: dict[str, str] = {}

# Knobs the recipes leave unset whose D-tree default differs from the knob
# default: slot -> D default (D envs.py).
_D_DEFAULTS: dict[str, object] = {
    "ar_norm_cost_estimate": True,
    "ar_norm_max_rows": 512,
    "ar_norm_o_proj": True,
    "ar_norm_qkv": True,
    "dcp_cand_exchange": "128-512",
    "dcp_gather_partners_min_bytes": 524288,
    "dcp_heads_merge_rh_cost_estimate": True,
    "dcp_heads_merge_rh_max_tokens": 512,
    "dcp_kv_owner_write": "64-512",
    "dcp_pallas_gather": "rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96",
    "dcp_q_after_kv": True,
    "dcp_q_gather_fp8": "1-48,128-512",
    "kv4_gather_min_tokens": 1024,
    "msa_decode_packed_ids": True,
    "router_weight_bf16": True,
    "route_before_gather": True,
    "sp_ag_qkv_min_tokens": 3072,
    "sp_gather_words": True,
    "sp_kv_first_min_tokens": 8192,
    "sp_oproj_exchange_min_tokens": 4096,
    "sp_oproj_exchange_quant": True,
}

# D defaults with no exact knob value: slot -> (profile value, reason).
_D_EQUIVALENT: dict[str, tuple[object, str]] = {
    "sp_qrs_payload": ("e4m3", "no D default (unused with sp_qrs off); the compliant payload"),
}

# Code the D tree ran unconditionally that is behind a knob here.
_D_ALWAYS: dict[str, object] = {
    **dict.fromkeys(
        (
            "msa_decode_pair8",
            "msa_decode_pv1",
            "msa_work_list_v2",
            "msa_decode_pair_lean",
            "msa_decode_pair_widths",
            "msa_decode_q_in_hbm",
            "msa_whole_page_copy",
            "msa_fp4_window_write",
            "msa_prefill_pairs_v3",
            "dcp_stream_candidates",
            "dcp_prefill_keys",
            "dcp_merge_small_tiles",
            "dcp_merge_net",
            "dcp_lse_free_merge",
            "dcp_hp_cand_words",
            "dcp_hp_run_split_keys",
            "dcp_q_send_exchange",
            "dcp_hp_landed",
            "dcp_hp_pairs_plan_ahead",
            "dcp_tile_picks",
            "hp_skip_empty_decode_rows",
            "qk_norm_rope_large_block",
            "decode_q_prerotate",
            "sc_exchange_sched_group",
            "moe_route_plan",
            "moe_fold_partial_tiles",
            "moe_fold_windows",
            "moe_fold_untiled_all",
            "moe_fold_small_buckets",
        ),
        True,
    ),
    "msa_work_list_max_tiles": 256,
    "k25_fold_max_rows": 2048,
    # D rotated head-major index queries in one pass unconditionally.
    "k29_glue": "iqrot",
}

_TRUE = ("true", "1", "yes", "on")
_FALSE = ("false", "0", "no", "off")


def _d_parse(kind: str, text: str):
    """The value the D tree read for `text` with parser `kind`."""
    if kind == "raw":
        return text
    if kind in ("str", "choice"):
        return text.strip()
    if kind == "fused_comms":
        return "" if text.strip().lower() in ("", "none") else text.strip()
    assert text.strip(), f"blank {kind} value"
    if kind in ("bool", "sp_qrs"):
        lowered = text.strip().lower()
        assert lowered in _TRUE + _FALSE, text
        on = lowered in _TRUE
        assert not (kind == "sp_qrs" and on), "D refused sp_qrs without a payload"
        return on
    if kind in ("int", "nonneg_int"):
        return int(text)
    if kind in ("float", "nonneg_float"):
        return float(text)
    raise AssertionError(f"unknown D parser {kind!r}")


def _expected(env: dict[str, str]) -> dict[str, object]:
    want = {slot: knob.default for slot, knob in KNOBS.items()}
    want.update(_D_DEFAULTS)
    want.update({slot: value for slot, (value, _) in _D_EQUIVALENT.items()})
    want.update(_D_ALWAYS)
    for name, text in env.items():
        slot, kind = _ENV_SLOTS[name[len(_PREFIX) :]]
        want[slot] = _d_parse(kind, text)
    return want


def test_tables_name_knobs():
    for table in (_D_DEFAULTS, _D_EQUIVALENT, _D_ALWAYS):
        assert set(table) <= set(KNOBS), sorted(set(table) - set(KNOBS))
    slots = [slot for slot, _ in _ENV_SLOTS.values()]
    assert set(slots) <= set(KNOBS), sorted(set(slots) - set(KNOBS))
    assert not set(slots) & (set(_D_DEFAULTS) | set(_D_EQUIVALENT) | set(_D_ALWAYS))


@pytest.mark.parametrize("env_set", ["s18c2", "ddp3"])
def test_every_recipe_key_maps_to_a_slot(env_set):
    env = _ENVS[env_set]
    assert env and all(name.startswith(_PREFIX) for name in env)
    unmapped = sorted(
        name
        for name in env
        if name[len(_PREFIX) :] not in _ENV_SLOTS and name not in _NOT_READ_IN_D
    )
    if unmapped:
        pytest.fail(f"{env_set}: TPU_MINIMAX_M3_* keys with no knob slot: {unmapped}")


@pytest.mark.parametrize("env_set", ["s18c2", "ddp3"])
def test_knob_parse_matches_the_d_parse(env_set):
    """A recipe spelling parses to the D tree's value through the knob too."""
    for name, text in _ENVS[env_set].items():
        slot, kind = _ENV_SLOTS[name[len(_PREFIX) :]]
        if kind == "fused_comms":
            continue  # the knob keeps "none"; its reader treats it as ""
        assert KNOBS[slot].parse(text) == _d_parse(kind, text), (name, text)


@pytest.mark.parametrize("name,env_set,dcp", _CASES)
def test_decode_profile_equals_the_d_environment(name, env_set, dcp):
    assert name in profiles.PROFILES
    got = plan.knob_values(
        _config(dcp=dcp, additional={"model_plan": {"profile": name}})
    )
    want = _expected(_ENVS[env_set])
    if env_set == "s18c2":
        # Same bits, on in the s18c2 D profile since 12-23 (no recipe env).
        want["dcp_cand_q_one_gather"] = True
    assert set(got) == set(want)
    diff = {s: (got[s], want[s]) for s in want if got[s] != want[s]}
    assert not diff, diff


def test_decode_profiles_differ_only_in_small_ar_path_fused_unpack_and_fa():
    a, b = (
        plan.knob_values(_config(dcp=dcp, additional={"model_plan": {"profile": n}}))
        for n, _, dcp in _CASES
    )
    differ = {s for s in a if a[s] != b[s]}
    assert differ == {"tp_ar_small_path", "staging_fused_unpack", "dcp_cand_q_one_gather"}
    assert (a["dcp_cand_q_one_gather"], b["dcp_cand_q_one_gather"]) == (True, False)
    assert (a["tp_ar_small_path"], b["tp_ar_small_path"]) == ("hier", "off")
    assert (a["staging_fused_unpack"], b["staging_fused_unpack"]) == (True, False)
