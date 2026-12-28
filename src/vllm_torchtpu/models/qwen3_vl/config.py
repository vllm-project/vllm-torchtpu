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
"""Startup checks of the Qwen3-VL family's opt-in TPU features."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import additional_config_flags

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUQwen3VLConfig(VerifyAndUpdateConfig):
    """Rejects the configs sequence-parallel prefill does not support.

    The platform checks the architecture and the compile sizes.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        key = additional_config_flags.SEQUENCE_PARALLEL_PREFILL_KEY
        if not additional_config_flags.additional_config_bool(vllm_config, key):
            return
        from vllm_torchtpu.platforms.tpu_platform import (
            validate_tensor_sequence_parallel,
        )

        validate_tensor_sequence_parallel(vllm_config, key)
        quantization = vllm_config.model_config.quantization
        if quantization is not None:
            # `SequenceParallelLinear` raises too, but after the weights loaded.
            raise NotImplementedError(
                f"{key} supports unquantized checkpoints, got "
                f"quantization={quantization!r}."
            )
        if vllm_config.weight_transfer_config is not None:
            # Like the megakernel's packed weights (guard_weight_update).
            raise NotImplementedError(
                f"{key} replicates weights at load, which a weight update "
                "would leave stale."
            )
