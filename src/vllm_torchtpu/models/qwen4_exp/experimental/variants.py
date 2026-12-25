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
# pyrefly: ignore-errors
"""Experimental Qwen3.8-Flash's switchable pieces (slots) and their variants.

``VARIANTS[slot][name]`` is a `Variant`: the feature values it sets and an
``eligible(vllm_config)`` rule. `profiles.py` lists, per profile, the variants
each slot may use in order of preference; `plan.py` picks the first eligible
one. Nothing here reads the environment or --additional-config.

A feature is named after the served reference config's variable that selected
it. `DEFAULTS` is each feature's reference default (the behavior with the
variable unset); unbound code (unit tests, tools) sees it. A variant lists the
features it sets to another value. Some features the agentx points set have no
reader yet (`test_profile_equivalence.AWAITING_READER`); they change nothing
until a reader lands.

Slot ``agentx_point``: the exact feature values of one served agentx point of
the mixed 256K curve (TP8, EP, MTP K=3): c1, c4, c8, c16 and c32 (the served
reference config: max_num_seqs 16, 32 at c32, megakernel on) and c48 (max_num_seqs
32, megakernel off). The points differ in values no config field tells apart
(c1-c16 share max_num_seqs), so each is a profile. Departures: c1-c32 leave
the Mamba tail fold off (`_NO_TAIL_FOLD`), since it breaks prefix-cache hits on
vLLM 0.34 without the reference's scheduler patch; c32 also pins the microbatch
overlap off (`_C32_NO_MICROBATCH`), which keeps the served decision: the fold
was what kept it off there.
"""

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any


def _always(vllm_config: Any) -> bool:
    return True


@dataclasses.dataclass(frozen=True)
class Variant:
    #: Feature name -> value this variant serves (see `plan.value`).
    features: Mapping[str, Any]
    eligible: Callable[[Any], bool] = _always


DEFAULTS: dict[str, Any] = {
    "FUSED_MOE_DECODE_EXACT_WIDTH": False,
    "FUSED_MOE_DECODE_KERNEL": False,
    "FUSED_MOE_DECODE_KERNEL_FOLD": "off",
    "FUSED_MOE_DECODE_KERNEL_PADDING_MASK": False,
    "LIBTPU_SC_ALL_GATHER_OFFLOAD": False,
    "LIBTPU_SC_REDUCE_SCATTER_OFFLOAD": False,
    "MOE_ADAPTIVE_2D_CHANNEL_SCALES": False,
    "MOE_ADAPTIVE_AG_LEAD_AXIS": False,
    "MOE_ADAPTIVE_COMBINE_LANDED": False,
    "MOE_ADAPTIVE_PREFILL_RUNGS": False,
    "MOE_ADAPTIVE_SKIP_UNROUTED": False,
    "MOE_FUSED_EP_SORTED_GATHER": False,
    "QWEN4_EXP_MAX_POOL_BYTES": None,
    "QWEN4_EXP_PACK_MAIN_KV": False,
    "QWEN4_EXP_PREFILL_SP": False,
    "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL": False,
    "QWEN4_EXP_PREFILL_SP_GATHER_FP8": False,
    "QWEN4_EXP_PREFILL_SP_MOE": False,
    "QWEN4_EXP_PREFILL_SP_SHARED_LOCAL": False,
    "TPU_ENABLE_GDN_DYNAMIC_TILING": False,
    "TPU_GDN_CHUNK_PAIR": False,
    "TPU_GDN_KERNEL_ZERO_OUT": False,
    "TPU_GDN_RAW_BA": False,
    "TPU_GDN_RAW_QKV": False,
    "TPU_MOE_SKIP_PADDED_TOKENS": False,
    "TPU_QWEN4_HC_PREFILL_NORM": "vpu",
    "VLLM_KV_CACHE_LAYOUT": None,
    "VLLM_TPU_BLOCK_TABLE_PACK_DELTA": False,
    "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE": False,
    "VLLM_TPU_CANDIDATE_ONESHOT_GATHER": False,
    "VLLM_TPU_CANDIDATE_SAMPLING": False,
    "VLLM_TPU_CANDIDATE_VERIFY_LOGITS": False,
    "VLLM_TPU_CANDIDATE_VERIFY_RO": False,
    "VLLM_TPU_CANDIDATE_VERIFY_SEED": False,
    "VLLM_TPU_DIRECT_DISPATCH": False,
    "VLLM_TPU_DRAFT_CARRY_FUSED": False,
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": False,
    "VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD": False,
    "VLLM_TPU_DRAFT_SEED_EXTRAS": False,
    "VLLM_TPU_DRAFT_SEED_FUSED": False,
    "VLLM_TPU_DRAFT_SHARD_ARGMAX": False,
    "VLLM_TPU_ENVS_FREEZE": False,
    "VLLM_TPU_EXTRACT_AFTER_FORWARD": False,
    "VLLM_TPU_FAST_METADATA_BUILD": False,
    "VLLM_TPU_FUSED_DRAFT_LOOP": False,
    "VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL": False,
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": False,
    "VLLM_TPU_GDN_HOIST_METADATA": False,
    "VLLM_TPU_GDN_PREFILL_RAW_QKV": False,
    "VLLM_TPU_GDN_STEP_KERNEL_METADATA": False,
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": False,
    "VLLM_TPU_GIL_SWITCH_INTERVAL_US": 0,
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": False,
    "VLLM_TPU_HC_PREFILL_INJECT": False,
    "VLLM_TPU_HC_PREFILL_UP_T": False,
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": 0,
    "VLLM_TPU_HOST_TOKEN_LISTS": False,
    "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE": 0.01,
    "VLLM_TPU_KV_COORD_GROUP_REPLAY": False,
    "VLLM_TPU_KV_COORD_TAIL_SCAN": False,
    "VLLM_TPU_MAMBA_TAIL_FOLD": False,
    "VLLM_TPU_MAMBA_TAIL_FOLD_DCP": False,
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": 0,
    "VLLM_TPU_MEGAKERNEL": "",
    "VLLM_TPU_MK_AR_HIER_SMALL": False,
    "VLLM_TPU_MK_BUCKET_TUNE": False,
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE": False,
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": False,
    "VLLM_TPU_MK_DRAFT": False,
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": False,
    "VLLM_TPU_MK_DRAFT_LOOP": False,
    "VLLM_TPU_MK_EXPERT_COPIES": 0,
    "VLLM_TPU_MK_HC_FP8": False,
    "VLLM_TPU_MK_PLE_TRIM": False,
    "VLLM_TPU_MK_QSA_THR_FAST": "0",
    "VLLM_TPU_MK_QSA_UNION_SPLIT": 0,
    "VLLM_TPU_MK_QSA_XMERGE": False,
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": 0,
    "VLLM_TPU_MK_QSEL_ASYNC": False,
    "VLLM_TPU_MK_SCATTER_DEEP": False,
    "VLLM_TPU_MK_STACKED_QSA_WRITES": False,
    "VLLM_TPU_MK_TRYFWD_LEAN": False,
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": False,
    "VLLM_TPU_MK_WHOLE_L45": False,
    "VLLM_TPU_MK_WHOLE_L47": False,
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": False,
    "VLLM_TPU_MTP_DRAFT_PADDING_MASK": False,
    "VLLM_TPU_MTP_DRAFT_ROWS": False,
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": False,
    "VLLM_TPU_PAW_SKIP_FULL": False,
    "VLLM_TPU_PINNED_TOKEN_COPY": False,
    "VLLM_TPU_PLE_CONV_HISTORY_FAST": False,
    "VLLM_TPU_PLE_FUSED_GATE": False,
    "VLLM_TPU_PLE_HOST_FAST_LOOKUP": False,
    "VLLM_TPU_PLE_HOST_OVERLAP": False,
    "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS": 8,
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": 0,
    "VLLM_TPU_PREFLAT_FWD_ARGS": False,
    "VLLM_TPU_QSA_COMPRESSED_DCP": False,
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": False,
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": True,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX": False,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL": False,
    "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE": False,
    "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": False,
    "VLLM_TPU_QSA_DCP_PACK_LISTS": False,
    "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK": 1024,
    "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR": False,
    "VLLM_TPU_QSA_DCP_Q_GATHER": False,
    "VLLM_TPU_QSA_DCP_SHARD_MERGE": False,
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": False,
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": False,
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": False,
    "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD": False,
    "VLLM_TPU_QSA_DECODE_KV_BLOCK": 1024,
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": False,
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA": False,
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE": False,
    "VLLM_TPU_QSA_DECODE_QUERY_BLOCK": 0,
    "VLLM_TPU_QSA_DECODE_RPA_BKV": 256,
    "VLLM_TPU_QSA_DECODE_RPA_LANES": 8,
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": 0,
    "VLLM_TPU_QSA_DECODE_RPA_SKIP_EMPTY": 0,
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": False,
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": 256,
    "VLLM_TPU_QSA_DECODE_SLOT_READ": False,
    "VLLM_TPU_QSA_DECODE_TOKEN_SHARD": False,
    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION": False,
    "VLLM_TPU_QSA_FUSED_DCP_BLOCKS": False,
    "VLLM_TPU_QSA_INDEXER_HOIST_META": False,
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": False,
    "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY": False,
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": False,
    "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD": False,
    "VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT": False,
    "VLLM_TPU_QSA_MAIN_KV_DCP": 0,
    "VLLM_TPU_QSA_MAIN_RUN_WRITE": True,
    "VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE": 512,
    "VLLM_TPU_QSA_MTP_KV_DCP": False,
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA": False,
    "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER": False,
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": False,
    "VLLM_TPU_QSA_PREFILL_BITSET_RANGED": False,
    "VLLM_TPU_QSA_PREFILL_BOUND_STAB": "",
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": 256,
    "VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK": 0,
    "VLLM_TPU_QSA_PREFILL_LANE_SUM": "",
    "VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX": "",
    "VLLM_TPU_QSA_PREFILL_LEAN": False,
    "VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER": False,
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": False,
    "VLLM_TPU_QSA_PREFILL_PAGE_COPIES": False,
    "VLLM_TPU_QSA_PREFILL_PREFIX_PAGES": False,
    "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD": False,
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": False,
    "VLLM_TPU_QSA_PREFILL_UNION_CAP": 12288,
    "VLLM_TPU_QSA_PREFILL_UNION_DCP": False,
    "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": 1024,
    "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT": 32768,
    "VLLM_TPU_QSA_PREFILL_UNION_WALK": 0,
    "VLLM_TPU_QSA_PREFILL_VPU": "",
    "VLLM_TPU_QSA_PREFIX_SLICE": False,
    "VLLM_TPU_QSA_RING_DMA_BATCH": 0,
    "VLLM_TPU_QSA_RING_SELECT": False,
    "VLLM_TPU_QSA_VISIBLE_BYPASS": False,
    "VLLM_TPU_QWEN4_FUSED_PREP": False,
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": False,
    "VLLM_TPU_QWEN4_NGRAM_WINDOW": "",
    "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS": False,
    "VLLM_TPU_RPA_SCHEDULE_HBM": False,
    "VLLM_TPU_SAMPLER_CANDIDATES_ONLY": False,
    "VLLM_TPU_SAMPLING_COPIES_WHOLE": False,
    "VLLM_TPU_SAMPLING_PARAMS_MEMO": False,
    "VLLM_TPU_SAMPLING_PARAMS_REUSE": False,
    "VLLM_TPU_SEED_COPIES_LATE": False,
    "VLLM_TPU_SEGMENT_TOKENIZE": False,
    "VLLM_TPU_SORTED_SEARCH_MASK": False,
    "VLLM_TPU_SPEC_TAIL_COMPILED": False,
    "VLLM_TPU_SPLIT_DIRECT_CALL": False,
    "VLLM_TPU_SP_MICROBATCH_OVERLAP": False,
    "VLLM_TPU_STAGED_WALK_CLASS_GATHER": False,
    "VLLM_TPU_STAGE_ENTRIES_CACHE": False,
    "VLLM_TPU_STEADY_DECODE_METADATA": False,
    "VLLM_TPU_STEADY_METADATA_REUSE": False,
    "VLLM_TPU_SUBST_EXTRACT_FUSED": False,
    "VLLM_TPU_SUBST_FRESH_IDS": False,
    "VLLM_TPU_SUBST_IN_STEP_INPUTS": False,
    "VLLM_TPU_TOKEN_PADDING_REUSE": False,
    "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS": 0,
    "VLLM_TPU_VERIFY_FUSED": False,
    "VLLM_TPU_VERIFY_FUSED_READ_OFFSETS": False,
    "VLLM_TPU_VERIFY_ONE_DRAW": False,
    "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS": True,
    "VLLM_TPU_ZERO_PADDED_SEQ_LENS": False,
}

# The same value in every served agentx setup (c1-c48).

_AGENTX: dict[str, Any] = {
    "FUSED_MOE_DECODE_KERNEL": True,
    "FUSED_MOE_DECODE_KERNEL_FOLD": "xla",
    "MOE_ADAPTIVE_AG_LEAD_AXIS": True,
    "QWEN4_EXP_PACK_MAIN_KV": True,
    "QWEN4_EXP_PREFILL_SP": True,
    "QWEN4_EXP_PREFILL_SP_MOE": True,
    "TPU_ENABLE_GDN_DYNAMIC_TILING": True,
    "TPU_GDN_CHUNK_PAIR": True,
    "TPU_MOE_SKIP_PADDED_TOKENS": True,
    "VLLM_KV_CACHE_LAYOUT": "NHD",
    "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE": True,
    "VLLM_TPU_FUSED_DRAFT_LOOP": True,
    "VLLM_TPU_GDN_HOIST_METADATA": True,
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": True,
    "VLLM_TPU_HC_PREFILL_INJECT": True,
    "VLLM_TPU_HC_PREFILL_UP_T": True,
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": 256,
    "VLLM_TPU_MTP_DRAFT_ROWS": True,
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": True,
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": True,
    "VLLM_TPU_QSA_DECODE_KV_BLOCK": 3328,
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA": True,
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE": True,
    "VLLM_TPU_QSA_DECODE_QUERY_BLOCK": 4,
    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION": True,
    "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY": True,
    "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD": True,
    "VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT": True,
    "VLLM_TPU_QSA_PREFILL_LEAN": True,
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": True,
    "VLLM_TPU_QSA_PREFIX_SLICE": True,
    "VLLM_TPU_QWEN4_FUSED_PREP": True,
    "VLLM_TPU_QWEN4_NGRAM_WINDOW": "1",
    "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS": True,
    "VLLM_TPU_SEGMENT_TOKENIZE": True,
    "VLLM_TPU_STAGED_WALK_CLASS_GATHER": True,
    "VLLM_TPU_VERIFY_FUSED": True,
}

# The same value at c1-c32 (the served reference config), not at c48.

_C1_C32: dict[str, Any] = {
    "FUSED_MOE_DECODE_EXACT_WIDTH": True,
    "MOE_ADAPTIVE_2D_CHANNEL_SCALES": True,
    "MOE_ADAPTIVE_SKIP_UNROUTED": True,
    "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL": True,
    "QWEN4_EXP_PREFILL_SP_GATHER_FP8": True,
    "TPU_GDN_KERNEL_ZERO_OUT": True,
    "TPU_GDN_RAW_BA": True,
    "TPU_GDN_RAW_QKV": True,
    "TPU_QWEN4_HC_PREFILL_NORM": "bf16ep64",
    "VLLM_TPU_BLOCK_TABLE_PACK_DELTA": True,
    "VLLM_TPU_CANDIDATE_ONESHOT_GATHER": True,
    "VLLM_TPU_CANDIDATE_SAMPLING": True,
    "VLLM_TPU_CANDIDATE_VERIFY_LOGITS": True,
    "VLLM_TPU_CANDIDATE_VERIFY_RO": True,
    "VLLM_TPU_CANDIDATE_VERIFY_SEED": True,
    "VLLM_TPU_DIRECT_DISPATCH": True,
    "VLLM_TPU_DRAFT_CARRY_FUSED": True,
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": True,
    "VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD": True,
    "VLLM_TPU_DRAFT_SEED_EXTRAS": True,
    "VLLM_TPU_DRAFT_SEED_FUSED": True,
    "VLLM_TPU_DRAFT_SHARD_ARGMAX": True,
    "VLLM_TPU_ENVS_FREEZE": True,
    "VLLM_TPU_FAST_METADATA_BUILD": True,
    "VLLM_TPU_GIL_SWITCH_INTERVAL_US": 200,
    "VLLM_TPU_HOST_TOKEN_LISTS": True,
    "VLLM_TPU_KV_COORD_GROUP_REPLAY": True,
    "VLLM_TPU_KV_COORD_TAIL_SCAN": True,
    "VLLM_TPU_MAMBA_TAIL_FOLD": True,
    "VLLM_TPU_MK_AR_HIER_SMALL": True,
    "VLLM_TPU_MK_BUCKET_TUNE": True,
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE": True,
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": True,
    "VLLM_TPU_MK_HC_FP8": True,
    "VLLM_TPU_MK_QSA_THR_FAST": "t",
    "VLLM_TPU_MK_QSA_UNION_SPLIT": 4,
    "VLLM_TPU_MK_QSA_XMERGE": True,
    "VLLM_TPU_MK_QSEL_ASYNC": True,
    "VLLM_TPU_MK_SCATTER_DEEP": True,
    "VLLM_TPU_MK_STACKED_QSA_WRITES": True,
    "VLLM_TPU_MK_TRYFWD_LEAN": True,
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": True,
    "VLLM_TPU_MK_WHOLE_L45": True,
    "VLLM_TPU_MK_WHOLE_L47": True,
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": True,
    "VLLM_TPU_MTP_DRAFT_PADDING_MASK": True,
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": True,
    "VLLM_TPU_PAW_SKIP_FULL": True,
    "VLLM_TPU_PLE_CONV_HISTORY_FAST": True,
    "VLLM_TPU_PLE_FUSED_GATE": True,
    "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS": 1024,
    "VLLM_TPU_PREFLAT_FWD_ARGS": True,
    "VLLM_TPU_QSA_DCP_PACK_LISTS": True,
    "VLLM_TPU_QSA_DECODE_RPA_SKIP_EMPTY": 16,
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA": True,
    "VLLM_TPU_QSA_PREFILL_BITSET_RANGED": True,
    "VLLM_TPU_QSA_PREFILL_BOUND_STAB": "1",
    "VLLM_TPU_QSA_PREFILL_PAGE_COPIES": True,
    "VLLM_TPU_QSA_PREFILL_PREFIX_PAGES": True,
    "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD": True,
    "VLLM_TPU_QSA_VISIBLE_BYPASS": True,
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": True,
    "VLLM_TPU_RPA_SCHEDULE_HBM": True,
    "VLLM_TPU_SAMPLER_CANDIDATES_ONLY": True,
    "VLLM_TPU_SAMPLING_PARAMS_MEMO": True,
    "VLLM_TPU_SAMPLING_PARAMS_REUSE": True,
    "VLLM_TPU_SPEC_TAIL_COMPILED": True,
    "VLLM_TPU_SPLIT_DIRECT_CALL": True,
    "VLLM_TPU_STAGE_ENTRIES_CACHE": True,
    "VLLM_TPU_STEADY_DECODE_METADATA": True,
    "VLLM_TPU_SUBST_EXTRACT_FUSED": True,
    "VLLM_TPU_SUBST_FRESH_IDS": True,
    "VLLM_TPU_SUBST_IN_STEP_INPUTS": True,
    "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS": 128,
    "VLLM_TPU_VERIFY_ONE_DRAW": True,
    "VLLM_TPU_ZERO_PADDED_SEQ_LENS": True,
}

_C1_ONLY: dict[str, Any] = {
    "MOE_FUSED_EP_SORTED_GATHER": True,
    "QWEN4_EXP_MAX_POOL_BYTES": 61603840000,
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": 256,
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=32,wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_DRAFT": True,
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": True,
    "VLLM_TPU_MK_EXPERT_COPIES": 21,
    "VLLM_TPU_PINNED_TOKEN_COPY": True,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": 1024,
    "VLLM_TPU_QSA_PREFILL_VPU": "2",
    "VLLM_TPU_STEADY_METADATA_REUSE": True,
}

_C4_ONLY: dict[str, Any] = {
    "LIBTPU_SC_REDUCE_SCATTER_OFFLOAD": True,
    "QWEN4_EXP_MAX_POOL_BYTES": 61603840000,
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": 256,
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=32,wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_DRAFT": True,
    "VLLM_TPU_MK_DRAFT_LOOP": True,
    "VLLM_TPU_MK_EXPERT_COPIES": 21,
    "VLLM_TPU_PINNED_TOKEN_COPY": True,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": 1024,
    "VLLM_TPU_QSA_PREFILL_VPU": "2",
    "VLLM_TPU_STEADY_METADATA_REUSE": True,
}

_C8_ONLY: dict[str, Any] = {
    "LIBTPU_SC_REDUCE_SCATTER_OFFLOAD": True,
    "MOE_FUSED_EP_SORTED_GATHER": True,
    "QWEN4_EXP_MAX_POOL_BYTES": 61603840000,
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": 256,
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=32,wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_DRAFT": True,
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": True,
    "VLLM_TPU_MK_EXPERT_COPIES": 21,
    "VLLM_TPU_PINNED_TOKEN_COPY": True,
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": True,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": 1024,
    "VLLM_TPU_QSA_PREFILL_VPU": "2",
    "VLLM_TPU_STEADY_METADATA_REUSE": True,
}

_C16_ONLY: dict[str, Any] = {
    "MOE_ADAPTIVE_COMBINE_LANDED": True,
    "MOE_ADAPTIVE_PREFILL_RUNGS": True,
    "MOE_FUSED_EP_SORTED_GATHER": True,
    "QWEN4_EXP_MAX_POOL_BYTES": 61603840000,
    "QWEN4_EXP_PREFILL_SP_SHARED_LOCAL": True,
    "VLLM_TPU_GDN_PREFILL_RAW_QKV": True,
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": True,
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": 256,
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=64,wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_DRAFT": True,
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": True,
    "VLLM_TPU_MK_EXPERT_COPIES": 21,
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": 2,
    "VLLM_TPU_PINNED_TOKEN_COPY": True,
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": 20,
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": True,
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": True,
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": True,
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": 1024,
    "VLLM_TPU_QSA_DECODE_SLOT_READ": True,
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": True,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": 1024,
    "VLLM_TPU_QSA_PREFILL_VPU": "2",
    "VLLM_TPU_QSA_RING_DMA_BATCH": 32,
    "VLLM_TPU_QSA_RING_SELECT": True,
    "VLLM_TPU_STEADY_METADATA_REUSE": True,
    "VLLM_TPU_VERIFY_FUSED_READ_OFFSETS": True,
}

_C32_ONLY: dict[str, Any] = {
    "FUSED_MOE_DECODE_KERNEL_PADDING_MASK": True,
    "LIBTPU_SC_REDUCE_SCATTER_OFFLOAD": True,
    "MOE_ADAPTIVE_COMBINE_LANDED": True,
    "MOE_ADAPTIVE_PREFILL_RUNGS": True,
    "QWEN4_EXP_MAX_POOL_BYTES": 0,
    "QWEN4_EXP_PREFILL_SP_SHARED_LOCAL": True,
    "VLLM_TPU_EXTRACT_AFTER_FORWARD": True,
    "VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL": True,
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": True,
    "VLLM_TPU_GDN_PREFILL_RAW_QKV": True,
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": True,
    "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE": 0.0,
    "VLLM_TPU_MAMBA_TAIL_FOLD_DCP": True,
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=64,wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": 2,
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": 20,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX": True,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL": True,
    "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE": True,
    "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": True,
    "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK": 0,
    "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR": True,
    "VLLM_TPU_QSA_DCP_Q_GATHER": True,
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": True,
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": True,
    "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD": True,
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": True,
    "VLLM_TPU_QSA_DECODE_RPA_BKV": 512,
    "VLLM_TPU_QSA_DECODE_RPA_LANES": 4,
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": 128,
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": True,
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": 1024,
    "VLLM_TPU_QSA_DECODE_SLOT_READ": True,
    "VLLM_TPU_QSA_INDEXER_HOIST_META": True,
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": True,
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": True,
    "VLLM_TPU_QSA_MAIN_KV_DCP": 2,
    "VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE": 1024,
    "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER": True,
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": True,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": 2048,
    "VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK": 256,
    "VLLM_TPU_QSA_PREFILL_LANE_SUM": "1",
    "VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX": "0",
    "VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER": True,
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": True,
    "VLLM_TPU_QSA_RING_DMA_BATCH": 32,
    "VLLM_TPU_QSA_RING_SELECT": True,
    "VLLM_TPU_SAMPLING_COPIES_WHOLE": True,
    "VLLM_TPU_SEED_COPIES_LATE": True,
    "VLLM_TPU_SORTED_SEARCH_MASK": True,
    "VLLM_TPU_SP_MICROBATCH_OVERLAP": True,
    "VLLM_TPU_TOKEN_PADDING_REUSE": True,
    "VLLM_TPU_VERIFY_FUSED_READ_OFFSETS": True,
}

_C48_ONLY: dict[str, Any] = {
    "LIBTPU_SC_REDUCE_SCATTER_OFFLOAD": True,
    "MOE_ADAPTIVE_PREFILL_RUNGS": True,
    "QWEN4_EXP_MAX_POOL_BYTES": 0,
    "QWEN4_EXP_PREFILL_SP_SHARED_LOCAL": True,
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": True,
    "VLLM_TPU_PLE_HOST_FAST_LOOKUP": True,
    "VLLM_TPU_PLE_HOST_OVERLAP": True,
    "VLLM_TPU_QSA_COMPRESSED_DCP": True,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX": True,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL": True,
    "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE": True,
    "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": True,
    "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR": True,
    "VLLM_TPU_QSA_DCP_Q_GATHER": True,
    "VLLM_TPU_QSA_DCP_SHARD_MERGE": True,
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": True,
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": True,
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": True,
    "VLLM_TPU_QSA_DECODE_RPA_BKV": 512,
    "VLLM_TPU_QSA_DECODE_RPA_LANES": 4,
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": 128,
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": True,
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": 1024,
    "VLLM_TPU_QSA_DECODE_SLOT_READ": True,
    "VLLM_TPU_QSA_DECODE_TOKEN_SHARD": True,
    "VLLM_TPU_QSA_FUSED_DCP_BLOCKS": True,
    "VLLM_TPU_QSA_INDEXER_HOIST_META": True,
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": True,
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": True,
    "VLLM_TPU_QSA_MAIN_KV_DCP": 2,
    # The agentx default; c48 does not set it.
    "VLLM_TPU_QSA_MAIN_RUN_WRITE": False,
    "VLLM_TPU_QSA_MTP_KV_DCP": True,
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": True,
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": True,
    "VLLM_TPU_QSA_RING_DMA_BATCH": 32,
    "VLLM_TPU_QSA_RING_SELECT": True,
}


# Served at c1-c32, off here: with the fold on (VLLM_TPU_MAMBA_TAIL_FOLD_UNIT
# 256 under a 512-token Mamba block) every prefix-cache hit restored a GDN /
# PLE state the step never wrote, at the fold unit and at the block alike: the
# target answered '!!!...' (token 0) to any prompt that hit the cache, and
# agentx c8 real acceptance fell to 1.01 (2.2 with the fold or prefix caching
# off). c32 (main-KV DCP, fold at the block) fell to 1.02 as well. The served
# reference ran the fold with its own vLLM 0.32 scheduler patch, which this
# tier does not carry (mamba_tail_fold.py). TODO: turn it back on once the
# fold's internal checkpoints restore what a miss computes on vLLM 0.34.
_NO_TAIL_FOLD: dict[str, Any] = {"VLLM_TPU_MAMBA_TAIL_FOLD": False}

# The served c32 point sets VLLM_TPU_SP_MICROBATCH_OVERLAP, but
# sequence_parallel._decide_microbatch() turned it off under the fold. With the
# fold off it would turn on, a path the served config never ran, so c32 keeps
# the served decision (off).
_C32_NO_MICROBATCH: dict[str, Any] = {"VLLM_TPU_SP_MICROBATCH_OVERLAP": False}


VARIANTS: dict[str, dict[str, Variant]] = {
    "agentx_point": {
        "c1": Variant({**_AGENTX, **_C1_C32, **_C1_ONLY, **_NO_TAIL_FOLD}),
        "c4": Variant({**_AGENTX, **_C1_C32, **_C4_ONLY, **_NO_TAIL_FOLD}),
        "c8": Variant({**_AGENTX, **_C1_C32, **_C8_ONLY, **_NO_TAIL_FOLD}),
        "c16": Variant({**_AGENTX, **_C1_C32, **_C16_ONLY, **_NO_TAIL_FOLD}),
        "c32": Variant(
            {**_AGENTX, **_C1_C32, **_C32_ONLY, **_NO_TAIL_FOLD, **_C32_NO_MICROBATCH}
        ),
        "c48": Variant({**_AGENTX, **_C48_ONLY}),
    },
}
