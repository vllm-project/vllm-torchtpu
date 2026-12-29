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
"""Qwen3-VL family (Qwen3-VL, Qwen3-VL-MoE and Cosmos3's reasoner).

This directory's TPU patches are in `patch.py`; the older ones
(`maybe_patch_qwen3_vl`, `maybe_patch_qwen3_vl_video_prompt`) stay in
`models/vllm/qwen3_vl_patch.py` for now, and moving them is a separate change.
vLLM registers the models. `register()` adds the config hook of `config.py` and
the runner hooks of `hooks.py`. The megakernel model folder is `megakernel/`.
"""


def register() -> None:
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu import additional_config_flags
    from vllm_torchtpu.models.qwen3_vl.config import TPUQwen3VLConfig
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    # A superset of the prefill architectures.
    architectures = additional_config_flags.SEQUENCE_PARALLEL_VISION_ARCHITECTURES
    for architecture in architectures:
        MODELS_CONFIG_MAP[architecture] = TPUQwen3VLConfig
    register_model_adapter(architectures, _hooks)


def _hooks(runner):
    from vllm_torchtpu.models.qwen3_vl import hooks

    return hooks.make(runner)
