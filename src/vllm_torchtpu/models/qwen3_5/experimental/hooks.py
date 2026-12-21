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
"""The decode profile's runner setup, at the start of every runner's
``__init__`` (``models/qwen3_5.register()`` registers it for the Qwen3.5 MoE
architectures; it runs only under the ``qwen3.8-2.4t-decode`` profile)."""

from typing import Any

import vllm_torchtpu.envs as envs  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
from vllm_torchtpu.models.qwen3_5 import decode_profile_features
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches

# The owner of this folder's compile cache key entries.
COMPILE_KEY_OWNER = "qwen3_5_experimental"
# The whole folder: decode_switches.py, which picks the kernel variants that
# trace, and this file sit outside the `kernels/`, `ops/` and `adapter/` dirs
# the compile cache key finds by itself.
COMPILE_KEY_PATHS = ("vllm_torchtpu/models/qwen3_5/experimental",)


def compile_key_factors(vllm_config: Any) -> dict[str, Any]:
    """The ragged exchange sizes the capacity buffers of the layers a
    placement places apart from the others'
    (``ops/ragged_a2a_adapter.capacity_factors``); without the exchange
    (TPU_MOE_RAGGED_A2A, or ``moe_exchange_module`` in the profile's off
    list) or a placement there are none."""
    if not (
        envs.TPU_MOE_RAGGED_A2A  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        and "moe_exchange_module" in decode_profile_features(vllm_config)
    ):
        return {}
    # Deferred: the layers package imports the models.
    from vllm_torchtpu.layers.adapter import expert_placement

    placement = expert_placement.current()
    if placement is None or not placement.layers:
        return {}
    return {"ragged_a2a_placed_layers": sorted(placement.layers)}


def setup(vllm_config: Any) -> None:
    """Resolve the decode switches of `vllm_config`, so a malformed
    ``tpu_decode_fast_paths`` section, an unknown path in its off list or a
    path left on without the path it needs fails before the model loads, and
    so does the ragged exchange without an explicit TPU_MOE_SKIP_PADDED_TOKENS;
    then add the folder and `compile_key_factors` to the compile cache key."""
    # Deferred: the compiler imports torch, torch_tpu and vLLM.
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    decode_switches.get(vllm_config)
    if (
        envs.TPU_MOE_RAGGED_A2A  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        and "moe_exchange_module" in decode_profile_features(vllm_config)
        and not envs.is_moe_skip_padded_tokens_explicit()  # noqa: E501  # experimental-env-read: main's MoE setting, explicit under the exchange
    ):
        raise ValueError(
            "TPU_MOE_RAGGED_A2A under the qwen3.8-2.4t-decode profile needs "
            "TPU_MOE_SKIP_PADDED_TOKENS set: 1 to keep padded tokens out of the "
            "exchange and the routing, or 0 to exchange and route them."
        )
    register_compile_cache_key(
        COMPILE_KEY_OWNER, paths=COMPILE_KEY_PATHS, env_factors=compile_key_factors
    )
