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

from vllm_torchtpu import additional_config_flags, additional_config_sections, envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUQwen3VLConfig(VerifyAndUpdateConfig):
    """Rejects the configs the sequence-parallel features do not support.

    The platform checks the architecture and the compile sizes.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        flags = additional_config_flags
        sections = additional_config_sections
        prefill = flags.additional_config_bool(
            vllm_config, sections.SEQUENCE_PARALLEL_PREFILL_KEY
        )
        vision = flags.additional_config_bool(
            vllm_config, sections.SEQUENCE_PARALLEL_VISION_KEY
        )
        if prefill:
            from vllm_torchtpu.platforms.tpu_platform import (
                validate_tensor_sequence_parallel,
            )

            validate_tensor_sequence_parallel(
                vllm_config, sections.SEQUENCE_PARALLEL_PREFILL_KEY
            )
            quantization = vllm_config.model_config.quantization
            on_load = envs.QUANTIZE_ON_LOAD_PREFIXES
            if quantization is not None or on_load:
                # `SequenceParallelLinear` raises too, but after the weights loaded.
                raise NotImplementedError(
                    f"{sections.SEQUENCE_PARALLEL_PREFILL_KEY} supports unquantized "
                    f"checkpoints served unquantized, got quantization="
                    f"{quantization!r}, QUANTIZE_ON_LOAD_PREFIXES={on_load!r}."
                )
        if vision:
            parallel_config = vllm_config.parallel_config
            mm_config = vllm_config.model_config.multimodal_config
            if (
                parallel_config.tensor_parallel_size <= 1
                or parallel_config.pipeline_parallel_size > 1
                or vllm_config.lora_config is not None
                or (mm_config is not None and mm_config.mm_encoder_tp_mode == "data")
            ):
                raise NotImplementedError(
                    f"{sections.SEQUENCE_PARALLEL_VISION_KEY} needs a TP-sharded "
                    "vision tower: tensor_parallel_size > 1, no pipeline "
                    "parallelism, no LoRA and --mm-encoder-tp-mode weights."
                )
            # With no image or video allowed, upstream does not build the
            # tower, and `install` would fail only after the weights loaded.
            if mm_config is not None and all(
                mm_config.get_limit_per_prompt(m) == 0 for m in ("image", "video")
            ):
                raise ValueError(
                    f"{sections.SEQUENCE_PARALLEL_VISION_KEY} needs the vision tower, "
                    "which --language-model-only or --limit-mm-per-prompt 0 for "
                    "both image and video leaves unbuilt."
                )
        if (prefill or vision) and vllm_config.weight_transfer_config is not None:
            # Like the megakernel's packed weights (guard_weight_update).
            raise NotImplementedError(
                "Sequence-parallel prefill and vision replicate weights at "
                "load, which a weight update would leave stale."
            )
