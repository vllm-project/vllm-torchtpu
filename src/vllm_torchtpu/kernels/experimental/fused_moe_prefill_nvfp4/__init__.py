# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 fused MoE prefill kernel (W4A16 default and W4A8 secondary arm).

Streams K-major ``float4_e2m1fn`` routed experts through a whole-expert VMEM
ring (``EP2 x TP4`` primary via ``expert_start``, ``TP8`` secondary), fuses the
TP8-sharded online-FP8 shared expert as one trailing visit, and combines +
all-reduces across ranks via chunked ``reduce-scatter + all-gather``.

``fused_moe_prefill_nvfp4_one_core`` (``one_core_build``: ``ONE_CORE_NVFP4``,
or ``ONE_CORE_NVFP4_ONE_STEP`` for a local I of 1024) runs one layer's
routed experts on one core with whole experts (TP1) or a TP slice of each:
``i_chunk``-column chunks through the ring (an F32 accumulator across them when
there are several), no shared expert and a local combine.
"""

from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4.kernel import (
    ONE_CORE_NVFP4,
    ONE_CORE_NVFP4_ONE_STEP,
    STAGE_A_NVFP4,
    ActMode,
    build_expert_kernel_nvfp4,
    can_use_fused_moe_prefill_nvfp4,
    fused_moe_prefill_nvfp4,
    fused_moe_prefill_nvfp4_one_core,
    fused_moe_prefill_nvfp4_one_core_unsupported_reason,
    fused_moe_prefill_nvfp4_stage_a,
    fused_moe_prefill_nvfp4_unsupported_reason,
    one_core_build,
)

__all__ = [
    "ONE_CORE_NVFP4",
    "ONE_CORE_NVFP4_ONE_STEP",
    "STAGE_A_NVFP4",
    "ActMode",
    "build_expert_kernel_nvfp4",
    "can_use_fused_moe_prefill_nvfp4",
    "fused_moe_prefill_nvfp4",
    "fused_moe_prefill_nvfp4_one_core",
    "fused_moe_prefill_nvfp4_one_core_unsupported_reason",
    "fused_moe_prefill_nvfp4_stage_a",
    "fused_moe_prefill_nvfp4_unsupported_reason",
    "one_core_build",
]
