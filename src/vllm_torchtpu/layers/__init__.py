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
from vllm_torchtpu import patch_registry

# Imported for their registration side effects; the out-of-tree
# RowParallelLinear in `linear` and GateLinear in `gate_linear` only affect
# layers built after the import, so this module must be imported before any
# model is constructed.
import sys

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import attention as attention
from vllm_torchtpu.layers.adapter import gate_linear as gate_linear
from vllm_torchtpu.layers.adapter import linear as linear
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.tokenizers import register_tokenizers


def register_layers() -> None:
    patch_registry.apply("plugin_load")
    register_models()
    register_model_directories()
    register_tokenizers()
    # Loaded in every vLLM process: lets the stall watchdog dump their stacks
    # (no-op unless VLLM_TPU_STALL_WATCHDOG_S > 0).
    from vllm_torchtpu.stall_watchdog import install_signal_dump

    install_signal_dump()
    # Process configuration, set here because every vLLM process loads this
    # plugin (engine core and workers alike).
    if envs.VLLM_TPU_GIL_SWITCH_INTERVAL_US:
        sys.setswitchinterval(envs.VLLM_TPU_GIL_SWITCH_INTERVAL_US / 1e6)
