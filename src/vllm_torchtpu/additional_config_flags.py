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
"""`--additional-config` switches and settings.

Kept free of vLLM model-layer imports so the platform can validate values at
startup.
"""

from typing import TYPE_CHECKING, Any, cast

from vllm_torchtpu.additional_config_sections import (
    DEFER_KV_CONNECTOR_INIT_KEY,
    DENSE_SEQUENCE_PARALLEL_KEY,
    DENSE_SP_HIER_RS_KEY,
    GC_AT_WAITS_KEY,
    MOE_ROUTING_COUNTS_DIR_KEY,
    ROUTING_MOE_GMM_VMEM_FRACTION_KEY,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The modes of DENSE_SP_HIER_RS_KEY, checked by dense_sp_hier_rs_mode.
_DENSE_SP_HIER_RS_VALUES = frozenset({"off", "bf16", "fp8"})

# The architectures `tpu_sequence_parallel_prefill` supports (the key is
# SEQUENCE_PARALLEL_PREFILL_KEY in additional_config_sections.py).
SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES = (
    "Qwen3VLForConditionalGeneration",
    "Cosmos3ForConditionalGeneration",
)

# The architectures `tpu_sequence_parallel_vision` supports (the key is
# SEQUENCE_PARALLEL_VISION_KEY in additional_config_sections.py).
SEQUENCE_PARALLEL_VISION_ARCHITECTURES = (
    *SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES,
    "Qwen3VLMoeForConditionalGeneration",
)

# PrefixAwareScheduler also counts the prompt tokens an `ExternalPrefixProbe`
# KV connector (host offload) could load as warm. Off by default because host
# tokens still need new HBM blocks at admission; it becomes the default (and
# this key goes away) once an on/off A/B at high KV usage on a host-offload
# config shows a p90 E2EL and TPS gain. See docs/reference/env_vars.md.
PAW_CONNECTOR_WARMTH_KEY = "paw_connector_warmth"


def _additional_config(vllm_config: "VllmConfig | None") -> dict[str, Any] | None:
    if vllm_config is None:
        return None
    extra = vllm_config.additional_config
    # Treat None or non-dict test stubs (e.g. MagicMock) as unset.
    if not isinstance(extra, dict):
        return None
    return cast("dict[str, Any]", extra)


def additional_config_bool(
    vllm_config: "VllmConfig | None",
    key: str,
    *,
    default: bool = False,
) -> bool:
    """Returns `additional_config[key]` (or `default`); a non-bool raises."""
    additional_config = _additional_config(vllm_config)
    if additional_config is None:
        return default
    value = additional_config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{key!r}] must be a bool, got {value!r}")
    return value


def routing_moe_gmm_vmem_fraction(vllm_config: "VllmConfig | None") -> float | None:
    """Returns `additional_config[ROUTING_MOE_GMM_VMEM_FRACTION_KEY]`, or None
    when unset; a value that isn't a number in (0, 1] raises."""
    if vllm_config is None:
        return None
    extra = vllm_config.additional_config
    # Treat None or non-dict test stubs (e.g. MagicMock) as unset.
    if not isinstance(extra, dict):
        return None
    value = cast("dict[str, Any]", extra).get(ROUTING_MOE_GMM_VMEM_FRACTION_KEY)
    if value is None:
        return None
    # A bool is an int, so True would otherwise read as 1. nan fails the range
    # test: every comparison with nan is False.
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not 0 < value <= 1
    ):
        raise ValueError(
            f"additional_config[{ROUTING_MOE_GMM_VMEM_FRACTION_KEY!r}] must be a "
            f"number greater than 0 and at most 1, got {value!r}"
        )
    return float(value)


def dense_sp_hier_rs_mode(vllm_config: "VllmConfig | None") -> str:
    """Returns `additional_config['tpu_dense_sp_hier_rs']` (`off|bf16|fp8`)."""
    additional_config = _additional_config(vllm_config)
    if additional_config is None:
        return "off"
    value = additional_config.get(DENSE_SP_HIER_RS_KEY, "off")
    if not isinstance(value, str) or value not in _DENSE_SP_HIER_RS_VALUES:
        raise ValueError(
            f"additional_config[{DENSE_SP_HIER_RS_KEY!r}] must be one of "
            f"{sorted(_DENSE_SP_HIER_RS_VALUES)}, got {value!r}"
        )
    if value != "off" and not additional_config_bool(
        vllm_config, DENSE_SEQUENCE_PARALLEL_KEY
    ):
        raise ValueError(
            f"additional_config[{DENSE_SP_HIER_RS_KEY!r}]={value!r} requires "
            f"additional_config[{DENSE_SEQUENCE_PARALLEL_KEY!r}] = True"
        )
    return value


def defer_kv_connector_init_enabled(vllm_config: "VllmConfig | None") -> bool:
    """Returns whether deferred KV connector registration is enabled."""
    return additional_config_bool(
        vllm_config, DEFER_KV_CONNECTOR_INIT_KEY, default=True
    )


def gc_at_waits_enabled(vllm_config: "VllmConfig | None") -> bool:
    """Returns whether young-generation GC at wait boundaries is enabled."""
    return additional_config_bool(vllm_config, GC_AT_WAITS_KEY, default=False)


def moe_routing_counts_dir(vllm_config: "VllmConfig | None") -> str:
    """Returns `additional_config[MOE_ROUTING_COUNTS_DIR_KEY]` ("" when unset); a
    value that is not a local path (a URI such as gs://...) raises."""
    extra = getattr(vllm_config, "additional_config", None)
    value = extra.get(MOE_ROUTING_COUNTS_DIR_KEY) if isinstance(extra, dict) else None
    if value is None:
        return ""
    if not isinstance(value, str) or "://" in value:
        raise ValueError(
            f"additional_config[{MOE_ROUTING_COUNTS_DIR_KEY!r}] must be a local "
            f"directory path, not a URI, got {value!r}"
        )
    return value
