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
"""DeepSeek-V4.1 serving policy, read from `--additional-config deepseek_v41`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from vllm.model_executor.models.config import DeepseekV4ForCausalLMConfig

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class ExecutionMode(StrEnum):
    # Every layer runs over every token of the step.
    FULL = "full"
    # Causal encoder-decoder: the decoder layers replay only the rows the step
    # needs, through vLLM's SWA bounded replay.
    CED = "ced"


class MoEBackend(StrEnum):
    GMM = "gmm"
    FUSED_EP_W4A8 = "fused_ep_w4a8"


@dataclass(frozen=True)
class DeepseekV41Config:
    execution: ExecutionMode = ExecutionMode.FULL
    moe: MoEBackend = MoEBackend.GMM

    @classmethod
    def parse(cls, value: dict) -> DeepseekV41Config:
        unknown = value.keys() - {"execution", "moe"}
        if unknown:
            raise ValueError(f"Unknown deepseek_v41 config fields: {sorted(unknown)}")
        return cls(
            execution=ExecutionMode(value.get("execution", ExecutionMode.FULL)),
            moe=MoEBackend(value.get("moe", MoEBackend.GMM)),
        )

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> DeepseekV41Config:
        additional = vllm_config.additional_config
        if not isinstance(additional, dict):
            raise TypeError("DeepSeek-V4.1 requires a dictionary additional_config")
        value = additional.get("deepseek_v41", {})
        if not isinstance(value, dict):
            raise TypeError("additional_config.deepseek_v41 must be an object")
        return cls.parse(value)

    def publish(self, vllm_config: VllmConfig) -> None:
        # The resolved policy, defaults included, is part of vLLM's config hash
        # and of the copy the engine core and the workers receive.
        resolved = {name: str(value) for name, value in asdict(self).items()}
        vllm_config.additional_config["deepseek_v41"] = resolved
        logger.info("DeepSeek-V4.1 serving policy: %s", resolved)


def _verify_fused_ep_environment() -> None:
    """Reject fused EP settings that the W4A8 path does not run with."""
    if envs.MOE_FUSED_EP_KERNEL_IMPL not in (None, "v2"):
        raise ValueError(
            "DeepSeek-V4.1 fused_ep_w4a8 runs fused EP MoE v2; "
            "remove MOE_FUSED_EP_KERNEL_IMPL"
        )
    if envs.MOE_REQUANTIZE_BLOCK_SIZE not in (None, 0, 512):
        raise ValueError(
            "DeepSeek-V4.1 fused_ep_w4a8 uses block 512; "
            "remove MOE_REQUANTIZE_BLOCK_SIZE"
        )
    if envs.MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE:
        raise ValueError(
            "DeepSeek-V4.1 uses the kernel's height tuning; "
            "remove MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE"
        )


def verify_policy(vllm_config: VllmConfig) -> None:
    """Check the serving policy against the rest of the config and publish it."""
    policy = DeepseekV41Config.from_vllm_config(vllm_config)
    parallel = vllm_config.parallel_config
    if vllm_config.kernel_config.moe_backend != "auto":
        raise ValueError(
            "DeepSeek-V4.1 selects its MoE path with "
            "additional_config.deepseek_v41.moe; leave --moe-backend=auto"
        )
    if policy.moe == MoEBackend.GMM and envs.USE_MOE_FUSED_EP_KERNEL:
        raise ValueError(
            "DeepSeek-V4.1 moe=gmm: remove USE_MOE_FUSED_EP_KERNEL and "
            "MOE_FUSED_EP_KERNEL_IMPL, or set additional_config.deepseek_v41.moe "
            "to fused_ep_w4a8"
        )
    if policy.moe == MoEBackend.FUSED_EP_W4A8:
        if not parallel.enable_expert_parallel:
            raise ValueError("fused_ep_w4a8 requires --enable-expert-parallel")
        # vLLM's DeepSeek-V4 code reads a checkpoint without the field as FP4.
        hf_config = vllm_config.model_config.hf_config
        if getattr(hf_config, "expert_dtype", "fp4") != "fp4":
            raise ValueError("fused_ep_w4a8 requires FP4 expert weights")
        _verify_fused_ep_environment()
    if policy.execution == ExecutionMode.CED:
        if parallel.prefill_context_parallel_size != 1:
            raise ValueError("ced requires --prefill-context-parallel-size=1")
        cache = vllm_config.cache_config
        if cache.enable_prefix_caching and not cache.swa_bounded_replay:
            raise ValueError("ced with prefix caching requires --swa-bounded-replay")
    policy.publish(vllm_config)


class TPUDeepseekV41Config(DeepseekV4ForCausalLMConfig):
    """vLLM's DeepSeek-V4 config hook, then the TPU serving policy."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        DeepseekV4ForCausalLMConfig.verify_and_update_config(vllm_config)
        verify_policy(vllm_config)
