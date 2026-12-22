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
"""Muse Spark inference on TPU.

Kept import-free: plugin registration imports this package at startup, and
the registry imports the model modules lazily by their module paths.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    for architecture, module in (
        ("MuseSparkForCausalLM", "model"),
        ("MuseSparkForConditionalGeneration", "multimodal"),
    ):
        ModelRegistry.register_model(
            architecture, f"vllm_torchtpu.models.muse_spark.{module}:{architecture}"
        )
