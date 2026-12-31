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
"""Gemma 4 TPU patches: DP vision encoder collectives and pre-MLP RMSNorm+FP8.

Gemma 4 is the only model wired for pre-MLP fused RMSNorm + FP8 quantization
because it is the only one this has been measured on (see tracking issue
#4714). ``Gemma4DecoderLayer.forward`` calls ``pre_feedforward_layernorm`` once
and passes its output straight to ``mlp``, whose forward calls ``gate_up_proj``
once on that input; arming relies on both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch.nn as nn
    from vllm.config import ModelConfig, VllmConfig

logger = init_logger(__name__)

_GEMMA4_MM_ARCHITECTURE = "Gemma4ForConditionalGeneration"


# TODO(google-pytorch/torch_tpu#7267): remove once vllm-torchtpu migrates to
# torch_tpu's `spmd_safe`, so the plugin can leave
# TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS at its default everywhere
# it sets it (`src/sitecustomize.py`, `env_override.py` and the test setup),
# or once Gemma 4 encodes through `MMEncoderManager` instead of eager
# `_dp_execute_and_gather`.
def maybe_patch_gemma4_mm_dp_encoder(
    model_config: ModelConfig | None = None,
) -> bool | None:
    """Rebind `gemma4_mm`'s TP collectives to isolated helpers for Gemma 4 MM.

    Returns `False` for other configs so the hook stays eligible later.
    """
    if model_config is None or model_config.architecture != _GEMMA4_MM_ARCHITECTURE:
        return False

    import vllm.model_executor.models.gemma4_mm as gemma4_mm

    from vllm_torchtpu.distributed.collectives import (
        isolated_all_gather,
        isolated_all_reduce,
    )

    gemma4_mm.tensor_model_parallel_all_reduce = isolated_all_reduce
    gemma4_mm.tensor_model_parallel_all_gather = isolated_all_gather
    logger.info(
        "Applied TPU patch: synchronized collectives for Gemma 4's "
        "data-parallel vision encoder."
    )
    return None


def _check_eligible(
    model_config: ModelConfig | None,
    vllm_config: VllmConfig | None,
) -> bool | None:
    """Checks flag, model type, chip, and incompatible settings.

    Returns:
        ``True`` if eligible, ``False`` to defer retry (per-``VllmConfig`` or
        non-Gemma 4 checks), or ``None`` for a permanent process-wide no-op.
    """
    if vllm_config is None:
        return False
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.FUSED_RMSNORM_FP8_KEY
    ):
        return False
    if model_config is None:
        return False
    model_type = model_config.hf_text_config.model_type
    if model_type != "gemma4_text":
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8 is ignored for model type %r: only Gemma 4 "
            "is supported, so the unfused path is kept",
            model_type,
        )
        return False
    if additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.DENSE_SEQUENCE_PARALLEL_KEY
    ):
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8 is ignored because "
            "tpu_dense_sequence_parallel is enabled: dense sequence "
            "parallelism replaces Gemma4DecoderLayer.forward, so the unfused "
            "path is kept"
        )
        return False
    if vllm_config.lora_config is not None:
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8 is ignored because LoRA is enabled: LoRA "
            "wraps gate_up_proj, so the unfused RMSNorm+Linear path is kept"
        )
        return False

    from vllm import envs as vllm_envs

    if vllm_envs.VLLM_BATCH_INVARIANT:
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8 is ignored because VLLM_BATCH_INVARIANT=1: "
            "the fused kernel is not bit-identical to unfused RMSNorm + FP8 "
            "quantization, so the unfused path is kept"
        )
        return None

    import jax.experimental.pallas.tpu as pltpu

    from vllm_torchtpu import tpu_info

    chip_version = tpu_info.get_chip_version()
    if chip_version != pltpu.ChipVersion.TPU_7X:
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8 is ignored on chip %s: the fused "
            "RMSNorm+FP8 kernel only supports TPU v7x, so the unfused path is kept",
            chip_version,
        )
        return None

    return True


def maybe_patch_gemma4_rmsnorm_fp8(
    model_config: ModelConfig | None = None,
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Registers the OOT `RMSNorm` subclass and fused op when opted in on v7x."""
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()

    eligible = _check_eligible(model_config, vllm_config)
    if eligible is not True:
        return eligible

    from vllm_torchtpu.layers.adapter import rmsnorm_fp8

    rmsnorm_fp8.register_rms_norm_oot()
    rmsnorm_fp8.register_op()
    logger.info("Applied TPU patch: Gemma 4 pre-MLP RMSNorm+FP8 OOT norm.")
    return None


def arm_gemma4_rmsnorm_fp8(
    model: nn.Module,
    vllm_config: VllmConfig,
) -> int:
    """Pairs Gemma 4 pre-MLP `RMSNorm` and `gate_up_proj` modules after load."""
    eligible = _check_eligible(vllm_config.model_config, vllm_config)
    if eligible is not True:
        return 0

    import jax.experimental.pallas.tpu as pltpu
    from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer

    from vllm_torchtpu.layers.adapter import rmsnorm_fp8

    forward = Gemma4DecoderLayer.forward
    if forward.__module__ != Gemma4DecoderLayer.__module__:
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8 is ignored because %s replaced "
            "Gemma4DecoderLayer.forward, so the unfused path is kept",
            forward.__module__,
        )
        return 0

    # Query static chip VMEM once outside Dynamo tracing so the compiled forward
    # path sees a plain integer constant rather than calling into tpu_info.
    vmem_capacity_bytes = int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )

    armed = 0
    for module in model.modules():
        if (
            isinstance(module, Gemma4DecoderLayer)
            and type(module).forward is forward
            and rmsnorm_fp8.arm_norm_and_proj(
                module.pre_feedforward_layernorm,
                module.mlp.gate_up_proj,
                vmem_capacity_bytes,
            )
        ):
            armed += 1
    if armed:
        logger.info(
            "Armed Gemma 4 pre-MLP fused RMSNorm+FP8 on %d decoder layers.",
            armed,
        )
    return armed


# Minimum token count for replicating Gemma 4 26B's small shared MLP
# (H=2816, F=2112) on TPU v7x: replicating eliminates the TP8 all-reduce
# (1.28x on prefill 8K, -6.58 ms/step), while v7x decode (B=64) regresses
# 0.895x because 8x larger weight reads outweigh fast v7x ICI psum. On TPU
# v6e-8, replication wins on both decode (1.10x) and prefill (1.19x).
REPLICATED_SHARED_MLP_MIN_TOKENS_V7X = 256
_MAX_REPLICATED_SHARED_MLP_INTERMEDIATE = 4096


def should_replicate_gemma4_shared_mlp(
    num_tokens: int,
    chip_version: object,
    *,
    intermediate_size: int = 2112,
    tp_size: int = 8,
) -> bool:
    """Whether to replicate Gemma 4 26B's small shared MLP instead of TP-sharding.

    Targets small lane-misaligned shared MLPs (``intermediate_size <= 4096`` and
    ``intermediate_size % (tp_size * 128) != 0``, e.g. Gemma 4 26B ``F=2112``
    under ``TP=8`` where ``F_local=264``). Enabled for all token counts on TPU
    v6e and for ``num_tokens >= 256`` (prefill) on TPU v7x; gated off on v7x
    decode where replicated weight reads regress latency.
    """
    if (
        num_tokens <= 0
        or tp_size <= 1
        or intermediate_size <= 0
        or intermediate_size > _MAX_REPLICATED_SHARED_MLP_INTERMEDIATE
        or intermediate_size % (tp_size * 128) == 0
    ):
        return False
    import jax.experimental.pallas.tpu as pltpu

    if chip_version == pltpu.ChipVersion.TPU_V6E:
        return True
    if chip_version == pltpu.ChipVersion.TPU_7X:
        return num_tokens >= REPLICATED_SHARED_MLP_MIN_TOKENS_V7X
    return False


def gather_replicated_shared_mlp_weights(
    gate_up_shards: list[object],
    down_shards: list[object],
) -> tuple[object, object]:
    """Reassemble TP-sharded Gemma 4 shared MLP weights into replicated form.

    Each rank's ``gate_up_shard`` has shape ``[2 * F_local, H]`` with packed
    ``[gate_local; up_local]`` halves, and ``down_shard`` has shape
    ``[H, F_local]``. Returns ``(gate_up_full [2 * F, H], down_full [H, F])``.
    """
    import torch

    gates, ups = [], []
    for shard in gate_up_shards:
        t = shard
        assert isinstance(t, torch.Tensor)
        g, u = t.chunk(2, dim=0)
        gates.append(g)
        ups.append(u)
    gate_up_full = torch.cat([torch.cat(gates, dim=0), torch.cat(ups, dim=0)], dim=0)
    down_full = torch.cat(
        [t for t in down_shards if isinstance(t, torch.Tensor)], dim=1
    )
    return gate_up_full.contiguous(), down_full.contiguous()


def replicated_gemma4_shared_mlp_forward(
    x: object,
    gate_up_weight: object,
    down_weight: object,
) -> object:
    """Zero-all-reduce GeGLU forward for a replicated Gemma 4 shared MLP."""
    import torch
    import torch.nn.functional as F

    assert isinstance(x, torch.Tensor)
    assert isinstance(gate_up_weight, torch.Tensor)
    assert isinstance(down_weight, torch.Tensor)
    gate_up = F.linear(x, gate_up_weight)
    gate, up = gate_up.chunk(2, dim=-1)
    act = F.gelu(gate, approximate="tanh") * up
    return F.linear(act, down_weight)
