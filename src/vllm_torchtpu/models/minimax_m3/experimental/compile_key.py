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
"""The experimental tier's part of the compile cache key: its sources and the
served reference settings it reads (`settings`, parsed by `envs`) that can
change a graph.
Host-only flags are left out, as the served reference's compile key ignored
them (its `_TPU_COMPILE_ENV_IGNORED`)."""

from typing import Any

from vllm_torchtpu.models.minimax_m3.experimental import envs, settings

OWNER = "minimax_m3"
PATHS = ("vllm_torchtpu/models/minimax_m3/experimental",)
# Host-only flags (the served reference's compile key ignored them).
IGNORED = frozenset(
    {
        "TPU_HOST_SAMPLING_PARAMS_REUSE",
        "TPU_HOST_STAGE_TIMING_HOST_ONLY",
        "TPU_RAIDEN_FLUSH_REAL_REUSE",
        "TPU_RAIDEN_LRU_REFRESH",
        "TPU_RAIDEN_STAGED_RESCUE",
        "TPU_RAIDEN_STAGED_RESCUE_SPLIT",
        "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY",
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB",
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS",
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB",
        "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH",
        "VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S",
        "VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S",
        "VLLM_TPU_PREFILL_COALESCE_TOKENS",
        "VLLM_TPU_PREFILL_DECODE_CADENCE",
        "VLLM_TPU_PREFILL_SRPT",
        "VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S",
        "VLLM_TPU_SIBLING_HOLD",
        "VLLM_TPU_SIBLING_HOLD_MAX_S",
        "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS",
    }
)


def env_factors(vllm_config: Any = None) -> dict[str, Any]:
    """Every experimental setting that can change a compiled graph, by
    value."""
    out: dict[str, Any] = {}
    for name in sorted(envs.environment_variables):
        if name in IGNORED:
            continue
        value = getattr(envs, name)
        out[name] = value if isinstance(value, (bool, int, float, str)) else repr(value)
    # Settings the kernels parse themselves (`settings.get`), by string.
    for name in sorted(set(settings.ACTIVE) - set(envs.environment_variables)):
        if name not in IGNORED:
            out[name] = settings.ACTIVE[name]
    return out


def register() -> None:
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    register_compile_cache_key(OWNER, paths=PATHS, env_factors=env_factors)
