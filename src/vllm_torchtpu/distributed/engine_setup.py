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
"""Process-local TPU setup shared by multiprocessing and Ray engine cores."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def setup_engine_core(
    vllm_config: "VllmConfig | None", *, activate_platform: bool
) -> None:
    from vllm_torchtpu import model_features, patch_registry, tpu_info

    # Before the engine-core patches: some install only for the features the
    # served model directory turns on (model_features).
    model_features.configure(vllm_config)
    tpu_info.configure_num_chips(vllm_config)
    if activate_platform:
        assert vllm_config is not None
        patch_registry.apply(
            "platform_activation",
            model_config=vllm_config.model_config,
            vllm_config=vllm_config,
        )
    patch_registry.apply("engine_core", vllm_config=vllm_config)
    from vllm_torchtpu.core.pp_chunk_scheduler import patch_engine_core_for_pp_chunks
    from vllm_torchtpu.distributed.pp_engine import patch_executor_for_pp_buffered

    patch_executor_for_pp_buffered(vllm_config)
    patch_engine_core_for_pp_chunks(vllm_config)
