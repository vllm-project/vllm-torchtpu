# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Typed DSV41 serving policy at vLLM's out-of-tree configuration boundary."""

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from vllm_torchtpu import rope_in_graph_flag
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class ExecutionMode(StrEnum):
    FULL = "full"
    CED = "ced"


class MoEBackend(StrEnum):
    GMM = "gmm"
    FUSED_EP_W4A8 = "fused_ep_w4a8"


@dataclass(frozen=True)
class DeepseekV41Config:
    execution: ExecutionMode = ExecutionMode.FULL
    moe: MoEBackend = MoEBackend.GMM

    @classmethod
    def parse(cls, value: dict) -> "DeepseekV41Config":
        unknown = value.keys() - {"execution", "moe", "expert_layout"}
        if unknown:
            raise ValueError(f"Unknown deepseek_v41 config fields: {sorted(unknown)}")
        layout = value.get("expert_layout")
        if layout is not None and not isinstance(layout, str):
            raise TypeError("deepseek_v41.expert_layout must be a string or null")
        if layout:
            # The static expert layout is not carried; only the checkpoint's
            # contiguous expert blocks (null) are served.
            raise ValueError(
                "deepseek_v41.expert_layout is not supported on this track"
            )
        return cls(
            execution=ExecutionMode(value.get("execution", "full")),
            moe=MoEBackend(value.get("moe", "gmm")),
        )

    @classmethod
    def from_vllm_config(cls, config: "VllmConfig") -> "DeepseekV41Config":
        additional = config.additional_config
        if not isinstance(additional, dict):
            raise TypeError("DSV41 requires a dictionary additional_config")
        value = additional.get("deepseek_v41")
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise TypeError("additional_config.deepseek_v41 must be an object")
        return cls.parse(value)

    def publish(self, config: "VllmConfig") -> None:
        # Canonical defaults participate in vLLM's config hash and worker copies.
        assert isinstance(config.additional_config, dict)
        resolved = asdict(self)
        config.additional_config["deepseek_v41"] = resolved
        logger.info("[DSV41] resolved serving policy: %s", resolved)


def verify_and_update_config(config: "VllmConfig") -> None:
    policy = DeepseekV41Config.from_vllm_config(config)
    if config.engram_config is None:
        from vllm.config import EngramConfig

        config.engram_config = EngramConfig(cpu_offload=False)
    parallel = config.parallel_config
    if config.kernel_config.moe_backend != "auto":
        raise ValueError(
            "TPU DSV41 uses additional_config.deepseek_v41.moe; "
            "leave --moe-backend=auto"
        )
    if policy.moe != MoEBackend.FUSED_EP_W4A8:
        raise NotImplementedError(
            "TPU DSV41 serves deepseek_v41.moe=fused_ep_w4a8 only"
        )
    if not parallel.enable_expert_parallel:
        raise ValueError("fused_ep_w4a8 requires --enable-expert-parallel")
    assert config.model_config is not None
    if config.model_config.hf_config.expert_dtype != "fp4":
        raise ValueError("fused_ep_w4a8 requires FP4 expert weights")
    if policy.execution == ExecutionMode.CED:
        if parallel.prefill_context_parallel_size != 1:
            raise ValueError("CED requires prefill-context-parallel-size=1")
        if (
            config.cache_config.enable_prefix_caching
            and not config.cache_config.swa_bounded_replay
        ):
            raise ValueError("CED with prefix caching requires --swa-bounded-replay")
    if rope_in_graph_flag.in_graph_enabled(config):
        # In-graph RoPE turns cos_sin_cache into rows computed on lookup, and
        # this model's kernels read the whole table.
        logger.warning_once(
            "[DSV41] The model's kernels read the precomputed RoPE table. "
            "Falling back to `tpu_rope_in_graph=false`."
        )
        config.additional_config[rope_in_graph_flag.KEY] = False
    policy.publish(config)


def engram_cpu_offload(config: "VllmConfig") -> bool:
    # Standalone callers (tests) may lack a resolved EngramConfig.
    if config.engram_config is None:
        return False
    return config.engram_config.cpu_offload
