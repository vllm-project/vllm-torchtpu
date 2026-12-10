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
"""ByteDance Seed-OSS on TPU.

Kept import-free: `register()` runs at plugin load in every process, and the
registry imports `model` lazily by its module path.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    # Over upstream's registration, which serves SeedOssForCausalLM through
    # the Transformers backend.
    ModelRegistry.register_model(
        "SeedOssForCausalLM",
        "vllm_torchtpu.models.seed_oss_36b.model:SeedOssForCausalLM",
    )
