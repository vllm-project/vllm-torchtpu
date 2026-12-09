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
"""Validated `--additional-config` switches.

Kept free of vLLM model-layer and framework imports so platform/config modules
can validate values at startup and models can read them through the same helper.
"""

from collections.abc import Collection
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Sequence parallelism for dense tensor-parallel decoder layers (wired for
# dense per-channel or per-tensor FP8 Gemma 4). Off by default.
DENSE_SEQUENCE_PARALLEL_KEY = "tpu_dense_sequence_parallel"

# Opt-in tokamax Batched RPA for dense Qwen4Exp attention layers, and optional
# FP8 attention dtype (QK/PV in FP8) on top of an FP8 KV cache.
ATTN_BATCHED_RPA_KEY = "tpu_attn_batched_rpa"
ATTN_DTYPE_KEY = "tpu_attn_dtype"
SUPPORTED_ATTN_DTYPE_NAMES: tuple[str, ...] = ("auto", "fp8", "fp8_e4m3")


def additional_config_bool(vllm_config: "VllmConfig | None", key: str) -> bool:
    """Returns `additional_config[key]` (default `False`); a non-bool raises."""
    if vllm_config is None or vllm_config.additional_config is None:
        return False
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    value = additional_config.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{key!r}] must be a bool, got {value!r}")
    return value


def additional_config_choice(
    vllm_config: "VllmConfig | None",
    key: str,
    allowed: Collection[str],
    *,
    default: str,
) -> str:
    """Returns normalized lowercase `additional_config[key]` from `allowed`."""
    if vllm_config is None or vllm_config.additional_config is None:
        return default
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    if key not in additional_config:
        return default
    raw = additional_config[key]
    normalized = raw.lower().strip() if isinstance(raw, str) else None
    if normalized is None or normalized not in allowed:
        raise ValueError(
            f"additional_config[{key!r}] must be one of {tuple(allowed)}, got {raw!r}."
        )
    return normalized
