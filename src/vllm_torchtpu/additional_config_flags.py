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
    ROUTING_MOE_GMM_VMEM_FRACTION_KEY,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# PrefixAwareScheduler also counts the prompt tokens an `ExternalPrefixProbe`
# KV connector (host offload) could load as warm. Off by default because host
# tokens still need new HBM blocks at admission; it becomes the default (and
# this key goes away) once an on/off A/B at high KV usage on a host-offload
# config shows a p90 E2EL and TPS gain. See docs/reference/env_vars.md.
PAW_CONNECTOR_WARMTH_KEY = "paw_connector_warmth"


def additional_config_bool(
    vllm_config: "VllmConfig | None",
    key: str,
    *,
    default: bool = False,
) -> bool:
    """Returns `additional_config[key]` (or `default`); a non-bool raises."""
    if vllm_config is None:
        return default
    extra = vllm_config.additional_config
    # Treat None or non-dict test stubs (e.g. MagicMock) as unset.
    if not isinstance(extra, dict):
        return default
    additional_config = cast("dict[str, Any]", extra)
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


def defer_kv_connector_init_enabled(vllm_config: "VllmConfig | None") -> bool:
    """Returns whether deferred KV connector registration is enabled."""
    return additional_config_bool(
        vllm_config, DEFER_KV_CONNECTOR_INIT_KEY, default=True
    )
