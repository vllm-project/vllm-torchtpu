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

# Opt-in remote token-owner scatter in tokamax routing MoE
# (`TPU_USE_ROUTING_MOE=1` with per-device tokens). Off by default.
# TODO: Which choice is faster depends on the TPU generation. Once each
# generation has numbers, pick the default per generation and keep this key as
# an override.
MOE_REMOTE_SCATTER_KEY = "tpu_moe_remote_scatter"

# The batched RPA kernel's tuned tile rules and tuned decode lanes
# (`calculate_block_sizes` in kernels/experimental/batched_rpa/wrapper.py) for
# every batched RPA attention layer and both DCP passes. They need an fp8
# SEQ_ALONG_LANE KV cache, and a layer whose batched RPA or DCP kernels would
# get any other cache refuses the key when it is built. Off by default; a
# model's config hook turns them on with `setdefault`, for such a cache only.
BATCHED_RPA_TUNED_TILES_KEY = "tpu_batched_rpa_tuned_tiles"

# Skip a batched RPA MIXED call whose schedule is empty (the wrapper's
# `skip_empty_mixed`), in every batched RPA attention layer and both DCP
# passes. Off by default; a model's config hook turns it on with `setdefault`.
BATCHED_RPA_SKIP_EMPTY_MIXED_KEY = "tpu_batched_rpa_skip_empty_mixed"

# Opt-in tokamax Batched RPA for dense Qwen4Exp attention layers. Off by default.
ATTN_BATCHED_RPA_KEY = "tpu_attn_batched_rpa"


def additional_config_bool(vllm_config: "VllmConfig | None", key: str) -> bool:
    """Returns `additional_config[key]` (default `False`); a non-bool raises."""
    if vllm_config is None or vllm_config.additional_config is None:
        return False
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    value = additional_config.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{key!r}] must be a bool, got {value!r}")
    return value
