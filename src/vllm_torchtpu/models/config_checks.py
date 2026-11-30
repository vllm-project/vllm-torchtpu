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
"""Config checks shared by the model directories' config hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_torchtpu import envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def reject_common_unsupported(vllm_config: VllmConfig, model_name: str) -> None:
    """Rejects features the calling model does not support on TPU.

    These are speculative decoding, pipeline and context parallelism, and
    sequence-parallel MoE.

    Args:
        vllm_config: The config being built.
        model_name: Names the model in the error messages.
    """
    if vllm_config.speculative_config is not None:
        raise NotImplementedError(
            f"{model_name} on TPU does not support speculative decoding yet; run "
            "without --speculative-config."
        )
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            f"{model_name} on TPU does not support pipeline parallelism; run with "
            "--pipeline-parallel-size 1."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            f"{model_name} on TPU does not support context parallelism yet; run with "
            "--prefill-context-parallel-size 1 and "
            "--decode-context-parallel-size 1."
        )
    # Checks the flag, not use_sequence_parallel_moe: on a first config build
    # the config hook runs before the platform patches that property, so it may
    # still be upstream's (EP, TP > 1, DP > 1). The flag is TPU's only switch
    # for it, so it is rejected whatever the layout.
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise NotImplementedError(
            f"{model_name} on TPU does not support sequence-parallel MoE; unset "
            "TPU_MOE_SEQUENCE_PARALLEL."
        )
