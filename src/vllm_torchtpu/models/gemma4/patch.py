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
"""Gemma 4 TPU patches: DP vision encoder collectives, pre-MLP RMSNorm+FP8,
and static suppress-token lookup for vocabulary-parallel sampling.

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
# or once Gemma 4 always encodes through `MMEncoderManager`: with
# `cudagraph_mm_encoder` off (vLLM's default) it still runs the eager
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


_GATED_MLP_ORIG_FORWARD_ATTR = "_tpu_fused_gated_mlp_orig_forward"


def _check_gated_mlp_eligible(
    model_config: ModelConfig | None,
    vllm_config: VllmConfig | None,
) -> bool | None:
    """Checks flag, model type, chip, and incompatible settings for gated MLP."""
    if vllm_config is None:
        return False
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.FUSED_GATED_MLP_FP8_KEY
    ):
        return False
    if model_config is None:
        return False
    model_type = model_config.hf_text_config.model_type
    if model_type != "gemma4_text":
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is ignored for model type %r: only Gemma 4 "
            "is supported, so the unfused path is kept",
            model_type,
        )
        return False
    if vllm_config.lora_config is not None:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is ignored because LoRA is enabled: LoRA "
            "wraps down_proj, so the unfused gated MLP path is kept"
        )
        return False

    from vllm import envs as vllm_envs

    if vllm_envs.VLLM_BATCH_INVARIANT:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is ignored because VLLM_BATCH_INVARIANT=1: "
            "the fused kernel is not bit-identical to unfused gated MLP + FP8 "
            "quantization, so the unfused path is kept"
        )
        return None

    import jax.experimental.pallas.tpu as pltpu

    from vllm_torchtpu import tpu_info

    chip_version = tpu_info.get_chip_version()
    if chip_version != pltpu.ChipVersion.TPU_7X:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is ignored on chip %s: the fused "
            "gated-MLP FP8 kernel only supports TPU v7x, so the unfused path is kept",
            chip_version,
        )
        return None

    return True


def maybe_patch_gemma4_gated_mlp_fp8(
    model_config: ModelConfig | None = None,
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Wraps `Gemma4MLP.forward` for armed instances when opted in on v7x."""
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()

    eligible = _check_gated_mlp_eligible(model_config, vllm_config)
    if eligible is not True:
        return eligible

    from vllm.model_executor.models.gemma4 import Gemma4MLP

    from vllm_torchtpu.layers.adapter import gated_mlp_fp8

    if not hasattr(Gemma4MLP, _GATED_MLP_ORIG_FORWARD_ATTR):
        orig_forward = Gemma4MLP.forward
        armed_attr = gated_mlp_fp8.FUSED_GATED_MLP_ARMED_ATTR

        def _fused_gemma4_mlp_forward(self, x):
            if not getattr(self, armed_attr, False):
                return orig_forward(self, x)
            gate_up, _ = self.gate_up_proj(x)
            out, _ = self.down_proj(gate_up)
            return out

        setattr(Gemma4MLP, _GATED_MLP_ORIG_FORWARD_ATTR, orig_forward)
        Gemma4MLP.forward = _fused_gemma4_mlp_forward  # type: ignore[method-assign]
        logger.info("Applied TPU patch: Gemma 4 fused gated-MLP FP8 forward.")
    return None


def arm_gemma4_gated_mlp_fp8(
    model: nn.Module,
    vllm_config: VllmConfig,
) -> int:
    """Arms eligible `Gemma4MLP` modules on the loaded target model."""
    eligible = _check_gated_mlp_eligible(vllm_config.model_config, vllm_config)
    if eligible is not True:
        return 0

    import jax.experimental.pallas.tpu as pltpu
    from vllm.model_executor.models.gemma4 import Gemma4MLP

    from vllm_torchtpu.layers.adapter import gated_mlp_fp8

    if not hasattr(Gemma4MLP, _GATED_MLP_ORIG_FORWARD_ATTR):
        maybe_patch_gemma4_gated_mlp_fp8(vllm_config.model_config, vllm_config)

    vmem_capacity_bytes = int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )

    armed = 0
    for module in model.modules():
        if isinstance(module, Gemma4MLP) and gated_mlp_fp8.arm_mlp(
            module, module.down_proj, vmem_capacity_bytes
        ):
            armed += 1
    if armed:
        logger.info(
            "Armed Gemma 4 fused gated-MLP FP8 on %d MLP layers.",
            armed,
        )
    return armed


def get_gemma4_suppress_token_ids(
    model: nn.Module,
    owner: nn.Module,
    org_vocab_size: int,
) -> tuple[bool, tuple[int, ...] | None]:
    """Extracts Gemma 4's static ``_suppress_token_ids`` when ``model`` is
    ``Gemma4ForConditionalGeneration`` using its standard ``compute_logits``.

    Returns:
        ``(False, None)`` for non-Gemma 4 models, overridden ``compute_logits``,
        or when ``_suppress_token_ids`` is absent, ``None``, or empty (so the
        caller falls back to the plain passthrough check).
        ``(True, None)`` when ``_suppress_token_ids`` is malformed or contains
        out-of-range token IDs.
        ``(True, ids)`` with a non-empty deduplicated tuple of valid token IDs.
    """
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

    if (
        not isinstance(model, Gemma4ForConditionalGeneration)
        or (
            type(model).compute_logits
            is not Gemma4ForConditionalGeneration.compute_logits
        )
        or getattr(model, "language_model", None) is not owner
    ):
        return False, None
    raw = getattr(model, "_suppress_token_ids", None)
    if raw is None:
        return False, None
    if not isinstance(raw, list | tuple):
        return True, None
    if not raw:
        return False, None
    cleaned: list[int] = []
    for tid in raw:
        if isinstance(tid, bool) or not isinstance(tid, int):
            return True, None
        if tid < 0 or tid >= org_vocab_size:
            return True, None
        cleaned.append(tid)
    return True, tuple(dict.fromkeys(cleaned))
