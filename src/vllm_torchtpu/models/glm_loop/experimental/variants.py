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
"""Switchable execution slots and variants for GLM-Loop on TPU.

Nothing here reads the environment or ``--additional-config``; ``plan.py``
resolves profiles against ``vllm_config`` using each variant's ``eligible``
predicate.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any


def _always(vllm_config: Any) -> bool:
    del vllm_config
    return True


def _is_pp4(vllm_config: Any) -> bool:
    parallel = getattr(vllm_config, "parallel_config", None)
    return int(getattr(parallel, "pipeline_parallel_size", 1)) == 4


def _is_pp1(vllm_config: Any) -> bool:
    parallel = getattr(vllm_config, "parallel_config", None)
    return int(getattr(parallel, "pipeline_parallel_size", 1)) == 1


@dataclasses.dataclass(frozen=True)
class Variant:
    """One switchable implementation for a GLM-Loop plan slot."""

    features: Mapping[str, Any]
    eligible: Callable[[Any], bool] = _always


DEFAULTS: dict[str, Any] = {
    "backbone_target": ("vllm_torchtpu.models.glm_loop.modeling_generic:GlmLoopModel"),
    "share_gather_kv": False,
    "use_slot_gkv": False,
    "compact_swa128": False,
    "compact_swa_inline_prior": False,
    "moe_exchange": "off",
    "moe_exchange_target": "",
    "paired_moe_fold_shared_experts": False,
    "pp4_handoff_depth": 1,
}

VARIANTS: dict[str, dict[str, Variant]] = {
    "backbone": {
        "generic": Variant(
            features={
                "backbone_target": (
                    "vllm_torchtpu.models.glm_loop.modeling_generic:GlmLoopModel"
                ),
            },
        ),
        "prefill_pp4": Variant(
            features={
                "backbone_target": (
                    "vllm_torchtpu.models.glm_loop.experimental."
                    "modeling_prefill_pp4:GlmLoopPrefillPP4Model"
                ),
                "compact_swa128": True,
                "compact_swa_inline_prior": True,
            },
            eligible=_is_pp4,
        ),
        "decode_legacy": Variant(
            features={
                "backbone_target": (
                    "vllm_torchtpu.models.vllm.glm_loop.model:GlmLoopModel"
                ),
            },
            eligible=_is_pp1,
        ),
    },
    "gkv_sharing": {
        "off": Variant(
            features={
                "share_gather_kv": False,
                "use_slot_gkv": False,
            },
        ),
        "slot_pingpong": Variant(
            features={
                "share_gather_kv": True,
                "use_slot_gkv": True,
            },
        ),
        "ephemeral": Variant(
            features={
                "share_gather_kv": True,
                "use_slot_gkv": False,
            },
        ),
    },
    "moe_exchange": {
        "off": Variant(
            features={
                "moe_exchange": "off",
                "moe_exchange_target": "",
                "paired_moe_fold_shared_experts": False,
            },
        ),
        "paired_ep4": Variant(
            features={
                "moe_exchange": "paired_ep4",
                "moe_exchange_target": (
                    "vllm_torchtpu.models.glm_loop.experimental."
                    "parallel.moe_exchange:forward"
                ),
                "paired_moe_fold_shared_experts": True,
            },
        ),
    },
    "pp4_handoff": {
        "depth1": Variant(features={"pp4_handoff_depth": 1}),
        "depth2": Variant(features={"pp4_handoff_depth": 2}),
    },
}
