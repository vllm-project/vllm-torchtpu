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
# Imported for their registration side effects; the out-of-tree
# RowParallelLinear in `linear` and GateLinear in `gate_linear` only affect
# layers built after the import, so this module must be imported before any
# model is constructed.
from vllm_torchtpu import envs as _envs
from vllm_torchtpu.layers.adapter import attention as attention
from vllm_torchtpu.layers.adapter import gate_linear as gate_linear
from vllm_torchtpu.layers.adapter import linear as linear
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.tokenizers import register_tokenizers

if _envs.TPU_FUSED_ADD_RMSNORM:
    # Out-of-tree RMSNorm; like `linear`, it must be registered before the
    # model is built. Flag off: the stock class, untouched.
    from vllm_torchtpu.layers.adapter import rmsnorm as rmsnorm  # noqa: F401


def register_layers() -> None:
    register_models()
    register_model_directories()
    register_tokenizers()
