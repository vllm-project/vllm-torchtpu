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
"""Boolean `--additional-config` switches.

Kept free of vLLM model-layer imports so the platform can validate values at
startup.
"""

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Sequence parallelism for dense tensor-parallel decoder layers (wired for
# dense per-channel or per-tensor FP8 Gemma 4). Off by default.
DENSE_SEQUENCE_PARALLEL_KEY = "tpu_dense_sequence_parallel"

# Sequence-parallel prefill with replicated dense weights for the Qwen3-VL
# dense text backbone (models/qwen3_vl/sequence_parallel_prefill.py), on the
# architectures below. Off by default: it costs (TP - 1) times each rank's
# dense weight shard of KV cache.
SEQUENCE_PARALLEL_PREFILL_KEY = "tpu_sequence_parallel_prefill"
SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES = (
    "Qwen3VLForConditionalGeneration",
    "Cosmos3ForConditionalGeneration",
)

# The Qwen3-VL vision tower run on each TP rank's rows with every rank's
# linear shards (models/qwen3_vl/sequence_parallel_vision.py). Off by default:
# it costs (TP - 1) times each rank's shard of the tower's linears.
SEQUENCE_PARALLEL_VISION_KEY = "tpu_sequence_parallel_vision"
SEQUENCE_PARALLEL_VISION_ARCHITECTURES = (
    *SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES,
    "Qwen3VLMoeForConditionalGeneration",
)

# Opt-in remote token-owner scatter in tokamax routing MoE: Qwen4Exp (pure EP
# with --enable-hc-sp) and `TPU_USE_ROUTING_MOE=1` with per-device tokens. Off
# by default.
# TODO: Which choice is faster depends on the TPU generation. Once each
# generation has numbers, pick the default per generation and keep this key as
# an override.
MOE_REMOTE_SCATTER_KEY = "tpu_moe_remote_scatter"

# Opt-in tokamax Batched RPA for dense Qwen4Exp attention layers. Off by default.
ATTN_BATCHED_RPA_KEY = "tpu_attn_batched_rpa"

# PrefixAwareScheduler also counts the prompt tokens an `ExternalPrefixProbe`
# KV connector (host offload) could load as warm. Off by default because host
# tokens still need new HBM blocks at admission; it becomes the default (and
# this key goes away) once an on/off A/B at high KV usage on a host-offload
# config shows a p90 E2EL and TPS gain. See docs/reference/env_vars.md.
PAW_CONNECTOR_WARMTH_KEY = "paw_connector_warmth"

# Defer KV connector cache registration (register_kv_caches,
# set_host_xfer_buffer_ops, register_runner) until after capture_model() and
# post-compile heap release so connector host staging buffers do not overlap
# with the XLA compilation host DRAM peak. On by default; setting False
# restores eager registration in initialize_from_config(), and
# VLLM_ELASTIC_EP_SCALE_UP_LAUNCH forces eager registration. Host-side startup
# sequencing only, so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
DEFER_KV_CONNECTOR_INIT_KEY = "tpu_defer_kv_connector_init"

# Opt-in startup log line with the engine's parallel configuration. Off by
# default. It changes no compiled graph, so it is listed in
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
EMIT_PLACEMENT_KEY = "tpu_emit_placement"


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


def defer_kv_connector_init_enabled(vllm_config: "VllmConfig | None") -> bool:
    """Returns whether deferred KV connector registration is enabled."""
    return additional_config_bool(
        vllm_config, DEFER_KV_CONNECTOR_INIT_KEY, default=True
    )
