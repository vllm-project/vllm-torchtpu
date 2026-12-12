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
"""DeepSeek-V4.1's experimental plan features and the variants that set them.

A feature is named after the environment variable that selected the behaviour
on the branch this track comes from. `DEFAULTS` holds each feature's value
with that variable unset; a `Variant` lists the features it sets to another
value, and `eligible(vllm_config)` says whether it may serve a config.
`profiles.py` names, per profile, the variants each slot may use; `plan.py`
picks the first eligible one. Nothing here reads the environment.

Slot ``serving``: the feature values of one served configuration.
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
    # keep-sorted start
    "MOE_FUSED_EP_V2_PLAN_KERNEL": False,
    "TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER": True,
    "TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY": True,
    "TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER": True,
    "TPU_DEEPSEEK_V41_DECODE_FUSION": "auto",
    "TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS": True,
    "TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD": False,
    "TPU_DEEPSEEK_V41_ENGRAM_FUSED_HASH": True,
    "TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP": True,
    "TPU_DEEPSEEK_V41_ENGRAM_HBM": "auto",
    "TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE": True,
    "TPU_DEEPSEEK_V41_ENGRAM_MASKS_IN_HASH": True,
    "TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER": True,
    "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH": 8,
    "TPU_DEEPSEEK_V41_MHC_EARLY_PREP": True,
    "TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES": True,
    "TPU_DEEPSEEK_V41_MHC_SHIFTED_T16": True,
    "TPU_DEEPSEEK_V41_QB_ROPE_EXACT_ROWS": True,
    "TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS": True,
    "TPU_FUSED_SPEC_NEXT_INPUTS": True,
    "TPU_GC_COLLECT_EVERY": 500,
    "TPU_GC_POLICY": "freeze",
    "TPU_INCREMENTAL_BLOCK_TABLE_UPLOAD": True,
    "TPU_INLINE_DEDUPLICATED_CALLS": True,
    "TPU_ONEHOT_TABLE_LOOKUP": True,
    "TPU_ROPE_PAIRED_ROWS": True,
    "VLLM_TPU_DETOK_PRIME_SUFFIX": False,
    "VLLM_TPU_DP_PREFIX_AFFINITY": False,
    "VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS": 4096,
    "VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN": 2,
    "VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE": 65536,
    "VLLM_TPU_DP_PROMPT_BACKLOG": False,
    "VLLM_TPU_DP_PROMPT_BACKLOG_MARGIN": 1.0,
    "VLLM_TPU_MXFP4_DEVICE_DEQUANT": True,
    "VLLM_TPU_SEGMENT_TOKENIZE": False,
    "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS": 33554432,
    "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS": 0,
    # keep-sorted end
}

VARIANTS: dict[str, dict[str, Variant]] = {
    "serving": {
        "reference": Variant({}),
        # The agentx benchmark server: DP8 + EP, DSpark K=5, 1M context.
        "agentx-dp8-ep-dspark": Variant(
            {
                # keep-sorted start
                "MOE_FUSED_EP_V2_PLAN_KERNEL": True,
                "VLLM_TPU_DETOK_PRIME_SUFFIX": True,
                "VLLM_TPU_DP_PREFIX_AFFINITY": True,
                "VLLM_TPU_DP_PROMPT_BACKLOG": True,
                "VLLM_TPU_SEGMENT_TOKENIZE": True,
                "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS": 64,
                # keep-sorted end
            }
        ),
    },
}
