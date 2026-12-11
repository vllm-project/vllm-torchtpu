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
"""Shared `--additional-config` switches and validators.

Kept free of vLLM model-layer and runner/torch_tpu imports so both the
platform startup validator and `core/` schedulers can import it cleanly.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Sequence parallelism for dense tensor-parallel decoder layers (wired for
# dense per-channel or per-tensor FP8 Gemma 4). Off by default.
DENSE_SEQUENCE_PARALLEL_KEY = "tpu_dense_sequence_parallel"

# Opt-in remote token-owner scatter in tokamax routing MoE
# (`TPU_USE_ROUTING_MOE=1` with per-device tokens). Off by default.
# TODO: Which choice is faster depends on the TPU generation. Once each
# generation has numbers, pick the default per generation and keep this key as
# an override.
MOE_REMOTE_SCATTER_KEY = "tpu_moe_remote_scatter"

# Opt-in ephemeral zero-decode shared-prefix fork-prefill fast path. Off by
# default.
FORK_PREFILL_KEY = "tpu_fork_prefill"

# Micro-coalescing window (in milliseconds) for grouping arriving zero-decode
# sibling requests into one fork-prefill step.
FORK_COALESCE_MS_KEY = "fork_coalesce_ms"
DEFAULT_FORK_COALESCE_MS = 0.0


def additional_config_bool(vllm_config: VllmConfig | None, key: str) -> bool:
    """Returns `additional_config[key]` (default `False`); a non-bool raises."""
    if vllm_config is None or vllm_config.additional_config is None:
        return False
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    value = additional_config.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{key!r}] must be a bool, got {value!r}")
    return value


def fork_coalesce_ms(vllm_config: Any) -> float:
    """Return the validated fork-prefill micro-coalescing window in ms."""
    if vllm_config is None or vllm_config.additional_config is None:
        return DEFAULT_FORK_COALESCE_MS
    extra = cast("dict[str, Any]", vllm_config.additional_config)
    if FORK_COALESCE_MS_KEY not in extra:
        return DEFAULT_FORK_COALESCE_MS
    raw = extra[FORK_COALESCE_MS_KEY]
    if raw is None:
        return DEFAULT_FORK_COALESCE_MS
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"additional_config[{FORK_COALESCE_MS_KEY!r}] must be a non-negative "
            f"number, got {raw!r}"
        )
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"additional_config[{FORK_COALESCE_MS_KEY!r}] must be a finite "
            f"number >= 0.0, got {raw!r}"
        )
    return value
