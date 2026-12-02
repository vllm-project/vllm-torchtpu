# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PcpStaticConfig:
    pcp_size: int
    interleave_size: int
    dcp_size: int
    pipeline_parallel_size: int
    async_scheduling: bool
    speculative_enabled: bool
    speculative_method: str | None
    num_speculative_tokens: int
    is_moe: bool
    expert_parallel: bool
    uses_contiguous_pcp_layout: bool = False
    is_kv_producer: bool = False
    is_kv_consumer: bool = False

    @property
    def enabled(self) -> bool:
        return self.pcp_size > 1

    @property
    def is_kv_producer_only(self) -> bool:
        return self.is_kv_producer and not self.is_kv_consumer


class PcpStaticSupportValidator:
    @staticmethod
    def from_vllm_config(vllm_config: Any) -> PcpStaticConfig:
        if vllm_config is None:
            return PcpStaticConfig(
                pcp_size=1,
                interleave_size=1,
                dcp_size=1,
                pipeline_parallel_size=1,
                async_scheduling=False,
                speculative_enabled=False,
                speculative_method=None,
                num_speculative_tokens=0,
                is_moe=False,
                expert_parallel=False,
            )

        parallel_config = vllm_config.parallel_config
        scheduler_config = vllm_config.scheduler_config
        speculative_config = vllm_config.speculative_config
        model_config = getattr(vllm_config, "model_config", None)
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)

        speculative_method = None
        num_speculative_tokens = 0
        if speculative_config is not None:
            speculative_method = speculative_config.method
            num_speculative_tokens = speculative_config.num_speculative_tokens

        is_kv_producer = bool(
            kv_transfer_config is not None
            and getattr(kv_transfer_config, "is_kv_producer", False)
        )
        is_kv_consumer = bool(
            kv_transfer_config is not None
            and (
                getattr(kv_transfer_config, "is_kv_consumer", False)
                or getattr(kv_transfer_config, "kv_role", None)
                in ("kv_consumer", "kv_both")
            )
        )

        return PcpStaticConfig(
            pcp_size=parallel_config.prefill_context_parallel_size,
            interleave_size=parallel_config.cp_kv_cache_interleave_size,
            dcp_size=parallel_config.decode_context_parallel_size,
            pipeline_parallel_size=parallel_config.pipeline_parallel_size,
            async_scheduling=bool(scheduler_config.async_scheduling),
            speculative_enabled=speculative_config is not None,
            speculative_method=speculative_method,
            num_speculative_tokens=num_speculative_tokens,
            is_moe=parallel_config.is_moe_model is True,
            expert_parallel=bool(parallel_config.enable_expert_parallel),
            uses_contiguous_pcp_layout=bool(
                getattr(model_config, "uses_contiguous_pcp_layout", False)
            ),
            is_kv_producer=is_kv_producer,
            is_kv_consumer=is_kv_consumer,
        )

    @staticmethod
    def validate_platform_config(
        vllm_config: Any,
        *,
        kv_cache_layout: str,
    ) -> PcpStaticConfig:
        config = PcpStaticSupportValidator.from_vllm_config(vllm_config)
        if (
            config.enabled
            and not config.uses_contiguous_pcp_layout
            and kv_cache_layout == "HND"
            and config.interleave_size % 128 != 0
        ):
            raise ValueError(
                "PCP with HND KV cache layout requires "
                "cp_kv_cache_interleave_size to be a multiple of 128, "
                f"got {config.interleave_size}."
            )
        if not config.enabled:
            return config

        if config.dcp_size > 1:
            raise NotImplementedError("PCP runner path does not support DCP yet.")
        if config.pipeline_parallel_size != 1:
            raise NotImplementedError(
                "PCP runner path does not support pipeline parallelism yet."
            )
        if config.is_moe and not config.expert_parallel:
            raise NotImplementedError(
                "PCP on an MoE model requires --enable-expert-parallel: "
                f"--prefill-context-parallel-size={config.pcp_size} without "
                "it would shard MoE experts across the PCP ranks, which the "
                "TPU MoE kernels do not implement. Add the flag, or drop "
                "--prefill-context-parallel-size."
            )
        if config.speculative_enabled:
            if config.speculative_method == "dspark":
                if not config.is_kv_producer_only:
                    raise NotImplementedError(
                        "PCP DSpark is only supported on prefill kv_producer "
                        "nodes for draft context KV handoff."
                    )
                if config.num_speculative_tokens < 1:
                    raise ValueError("PCP DSpark requires num_speculative_tokens >= 1.")
            else:
                if config.speculative_method != "mtp":
                    raise NotImplementedError(
                        "PCP speculative decoding currently requires method=mtp "
                        "(or method=dspark on a kv_producer)."
                    )
                if config.num_speculative_tokens != 1:
                    raise NotImplementedError(
                        "PCP MTP currently requires num_speculative_tokens=1."
                    )
        if config.interleave_size <= 0:
            raise ValueError(
                "PCP runner path requires cp_kv_cache_interleave_size > 0."
            )
        return config
