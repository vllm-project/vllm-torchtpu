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
"""MiniMax M3 tier settings: the served reference config's flags, by name.

The tier reads no environment variables. `envs` parses these settings with
the reference flags' names, parsers and defaults. `SERVED` holds the values
of the served r5 config (AgentX c32, DCP 2, 4-bit MSA caches, KV offload):
the default. A profile changes some of them
(`PROFILE_SETTINGS`, picked with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``); None
there drops a setting back to its parser default.

`configure(profile)` selects the profile's settings; the config hook, the
runner setup and the tier's schedulers call it in their process before the
tier's code reads a setting. A setting not listed takes its parser default.
`profile_settings(profile)` returns them without selecting them, and
`parse_bool` / `parse_int` are the parsers `envs` reads them with, so code
that must not change the process's settings (`minimax_m3.shared_features`)
reads a profile's values the same way.
"""

from typing import overload

# The served r5 values.
SERVED: dict[str, str] = {
    "MOE_FUSED_EP_KERNEL_IMPL": "v2",
    "MOE_REQUANTIZE_BLOCK_SIZE": "128",
    "ONEHOT_MOE_PERMUTE_THRESHOLD": "2048",
    "RAGGED_GATHER_REDUCE_VERSION": "v2",
    "TPU_COMPACT_NEW_REQ_TOKENS": "1",
    "TPU_DRAFT_DCP_PAIR_MERGE": "1",
    "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK": "1",
    "TPU_DSPARK_MARKOV_KERNEL": "1",
    "TPU_FP8_LM_HEAD": "1",
    "TPU_GMM_FP8_W8A8": "1",
    "TPU_GMM_V2_DECODE_STREAM": "1536:3@2048",
    "TPU_GMM_V2_DECODE_W13": "3072:2:2",
    "TPU_GMM_V2_K1_BODY": "pipe2ci",
    "TPU_GMM_V2_K1_PIPE_BUCKETS": "192:3",
    "TPU_GMM_V2_PREFILL_TILES": "256:128/192/256",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": "256",
    "TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT": "1",
    "TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE": "1",
    "TPU_MINIMAX_M3_FP8_DRAFT_LINEARS": "1",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes",
    "TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP": "64",
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "1024",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_G24": "1",
    "TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE": "2",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS": "224",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": "65",
    "TPU_MINIMAX_M3_MSA_MAX_FREE": "1",
    "TPU_MINIMAX_M3_MSA_MXU_MASK": "1",
    "TPU_MINIMAX_M3_MSA_MXU_PAGE_HITS": "1",
    "TPU_MINIMAX_M3_MSA_PAGE_CACHE_SORT": "packed",
    "TPU_MINIMAX_M3_MSA_PREFILL_ADAPTIVE": (
        "28:8:64:64:16.24.32.40.48.56.64;x94:8:96:64:8.16.24.32.40.48.56.64"
    ),
    "TPU_MINIMAX_M3_MSA_PREFILL_BLOCK_Q": "16",
    "TPU_MINIMAX_M3_MSA_PREFILL_K1": "split16+w56",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAGES_PER_STEP": "32",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAGE_CACHE": "512",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAGE_CACHE_TILE_PAGES": "64",
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": "3.5",
    "TPU_MINIMAX_M3_MSA_PREFILL_WIDTHS": "2/4/6/8/12/16/20/24",
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": "512",
    "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": "1",
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": "1",
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS": "4096",
    "TPU_MINIMAX_M3_SP_A2A_E4M3": "1",
    "TPU_MINIMAX_M3_SP_A2A_OPROJ": "gather",
    "TPU_MINIMAX_M3_SP_E4M3_QKV": "1",
    "TPU_MINIMAX_M3_SP_E4M3_SHARED": "1",
    "TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER": "1",
    "TPU_MINIMAX_M3_SP_FP8_GATHER": "1",
    "TPU_MINIMAX_M3_SP_FUSED_NORM": "1",
    "TPU_MINIMAX_M3_SP_MIN_TOKENS": "1024",
    "TPU_MINIMAX_M3_SP_MODE": "full",
    "TPU_MINIMAX_M3_SP_QRS": "1",
    "TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS": "4096",
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": "0",
    "TPU_MOE_EXPERT_PERMUTATION": "builtin:minimax_m31_agentx_perm",
    "TPU_MOE_FLAT_ROUTING_MIN_TOKENS": "1024",
    "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS": "1",
    "TPU_MOE_REPLICA_ASSIGN_MOVES": "1",
    "TPU_MOE_ROUTER_TOPK": "rowmax",
    "TPU_MOE_ROUTER_TOPK_VALUES": "1",
    "TPU_MOE_SINGLE_SORT": "1",
    "TPU_MOE_SKIP_PADDED_TOKENS": "1",
    "TPU_MOE_TC_COMBINE": "1",
    "TPU_MOE_TC_COMBINE_V2": "1",
    "TPU_MOE_VALID_COUNT_FROM_SORT": "1",
    "TPU_RAIDEN_FLUSH_REAL_REUSE": "1",
    "TPU_RAIDEN_LRU_REFRESH": "2",
    "TPU_RAIDEN_STAGED_RESCUE": "1",
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT": "1",
    "TPU_RELEASE_JAX_CACHES": "1",
    "TPU_REUSE_UNCHANGED_BLOCK_TABLES": "1",
    "TPU_SAMPLER_TOP_P_KERNEL": "1",
    "TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES": "1",
    "TPU_SC_RAGGED_GATHER_EVEN_SPLIT": "1",
    "TPU_SKIP_DEVICE_SAMPLING_METADATA": "1",
    "TPU_SKIP_UNREAD_CACHED_TOKEN_IDS": "1",
    "TPU_SPEC_GLUE_FUSION": "1",
    "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS": "auto",
    "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY": "1",
    "TPU_SPEC_SYNTHETIC_INGRAPH_RNG": "1",
    "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": "16",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_COST_ESTIMATE": "1",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_EARLY_D2D": "1",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "32",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "256",
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "3145728",
    "TPU_TP_PALLAS_SMALL_ALL_GATHER": "1",
    "TPU_TP_QAR_MIN_TOKENS": "1024",
    "USE_MOE_FUSED_EP_KERNEL": "1",
    "USE_MOE_SPARSE_CORE": "1",
    "VLLM_TPU_DETOK_PRIME_SUFFIX": "1",
    "VLLM_TPU_MOE_REDUNDANT_EXPERTS": "2",
    "VLLM_TPU_MOE_REDUNDANT_PLACEMENT": "builtin:minimax_m31_agentx_perm_rx2",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS": "12",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB": "16",
    "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH": "1",
    "VLLM_TPU_PREFILL_DECODE_CADENCE": "24",
    "VLLM_TPU_PREFILL_SPACING_FRAC": "0.7",
    "VLLM_TPU_PREFILL_SPACING_MIN_TOKENS": "8192",
    "VLLM_TPU_PREFILL_TPOT_TARGET_MS": "22",
    "VLLM_TPU_SEGMENT_TOKENIZE": "1",
}

# Profile name -> the settings it changes (None: back to the parser default).
PROFILE_SETTINGS: dict[str, dict[str, str | None]] = {
    # The served c4 config (AgentX c4, DCP 2, KV offload off).
    "agentx-c4": {
        "TPU_GMM_V2_DECODE_STREAM": "1536:3@512",
        "TPU_GMM_V2_K1_BODY": None,
        "TPU_GMM_V2_K1_PIPE_BUCKETS": None,
        "TPU_GMM_V2_PREFILL_TILES": "256:128/256@12288",
        "TPU_HOST_SAMPLING_PARAMS_REUSE": "1",
        "TPU_HOST_STAGE_TIMING_HOST_ONLY": "1",
        "TPU_HOST_TOKEN_PADDING_REUSE": "1",
        "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": "32",
        "TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT": "1",
        "TPU_MINIMAX_M3_FP8_CAST_IN_TORCH": "1",
        "TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS": "1024",
        "TPU_MINIMAX_M3_FP8_CAST_NORM": "1",
        "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose",
        "TPU_MINIMAX_M3_MSA_DECODE_G24": None,
        "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
        "TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE": None,
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS": None,
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": None,
        "TPU_MINIMAX_M3_MSA_MXU_PAGE_HITS": None,
        "TPU_MINIMAX_M3_MSA_PREFILL_K1": "1",
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": None,
        "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": None,
        "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": None,
        "TPU_MINIMAX_M3_SHARED_IN_COMBINE": None,
        "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS": None,
        "TPU_MINIMAX_M3_SP_E4M3_SHARED": None,
        "TPU_MINIMAX_M3_SP_QRS": None,
        "TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS": None,
        "TPU_MOE_DENSE_FP4_MAX_TOKENS": "0",
        "TPU_MOE_EXPERT_PERMUTATION": None,
        "TPU_MOE_NVFP4_SKIP_PADDED": "1",
        "TPU_MOE_REPLICA_ASSIGN_MOVES": None,
        "TPU_MOE_REPLICA_ASSIGN_REFINE": "16",
        "TPU_MOE_SKIP_PADDED_MIN_ROUTES": "2049",
        "TPU_MOE_TC_COMBINE_V2": None,
        "TPU_MOE_TP_DENSE_FP4_BD2": "1",
        "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": "24",
        "TPU_MOE_VALID_COUNT_FROM_SORT": None,
        "TPU_RAIDEN_LRU_REFRESH": None,
        "TPU_RELEASE_JAX_CACHES": None,
        "TPU_SC_RAGGED_GATHER_EVEN_SPLIT": None,
        "TPU_SKIP_UNREAD_CACHED_TOKEN_IDS": None,
        "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS": None,
        "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY": None,
        "TPU_SPEC_SUBST_EXTRACT_FUSION": "1",
        "TPU_SPEC_SYNTHETIC_HEAD_FUSION": "0",
        "TPU_TIGHT_VMEM": "1",
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_COST_ESTIMATE": None,
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_EARLY_D2D": None,
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64",
        "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824",
        "VLLM_TPU_MOE_REDUNDANT_EXPERTS": "8",
        "VLLM_TPU_MOE_REDUNDANT_PLACEMENT": "builtin:minimax_m31_agentx",
        "VLLM_TPU_PREFILL_DECODE_CADENCE": None,
        "VLLM_TPU_PREFILL_SPACING_FRAC": None,
        "VLLM_TPU_PREFILL_SPACING_MIN_TOKENS": None,
        "VLLM_TPU_PREFILL_TPOT_TARGET_MS": None,
    },
}

ACTIVE: dict[str, str] = dict(SERVED)


_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off")


def profile_settings(profile: str) -> dict[str, str]:
    """`profile`'s settings: `SERVED`, then the profile's changes."""
    values = dict(SERVED)
    for name, value in PROFILE_SETTINGS.get(profile, {}).items():
        if value is None:
            values.pop(name, None)
        else:
            values[name] = value
    return values


def configure(profile: str) -> None:
    """Make `profile`'s settings (`profile_settings`) the active ones."""
    ACTIVE.clear()
    ACTIVE.update(profile_settings(profile))


def parse_bool(name: str, value: str | None, default: bool = False) -> bool:
    """Setting `name`'s `value` as a bool: numeric strings ("0", "1"),
    boolean strings ("true", "false") and the yes/no and on/off spellings, in
    any case; unset or empty is `default`. Anything else raises: a misspelled
    flag is a launch-script bug, and silently falling back to the default
    hides it until someone wonders why the knob did nothing."""
    if value is None or value.strip() == "":
        return default
    value_lower = value.strip().lower()
    if value_lower in _TRUE_STRINGS:
        return True
    if value_lower in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"Invalid boolean value '{value}' for {name}. "
        f"Valid options: {_TRUE_STRINGS + _FALSE_STRINGS} "
        f"(any case)."
    )


def parse_int(name: str, value: str | None, default: int) -> int:
    """Setting `name`'s `value` as an int; unset or empty is `default`. An
    unparseable value raises rather than falling back, as in `parse_bool`."""
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid value '{value}' for {name}: must be an integer."
        ) from exc


@overload
def get(name: str) -> str | None: ...


@overload
def get(name: str, default: str) -> str: ...


def get(name: str, default: str | None = None) -> str | None:
    """The active value of setting `name`, else `default`."""
    return ACTIVE.get(name, default)
