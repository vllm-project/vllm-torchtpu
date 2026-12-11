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
"""The Qwen3.5 config hook: TPU serving defaults for Qwen3.5 engines.

``TPUQwen35MoeConfig`` is registered in vLLM's ``MODELS_CONFIG_MAP`` for the
architectures in ``settings.ARCHITECTURES``, so vLLM calls it from
``VllmConfig.__post_init__`` (before the platform's
``check_and_update_config``) for those models only. It keeps vLLM's own
Qwen3.5 checks, validates ``additional_config["qwen3_5"]``, refuses a
``qwen3_5`` or ``tpu_*`` section of ``additional_config`` that no reader in
this build claims (``additional_config_sections``), and applies the TPU
defaults below. Engines of other architectures get none of this.

Each default fills a value only when the user left it unset, so an explicit
command-line value always wins, and only on the engines it was measured on:
Qwen3.5-397B-A17B on TPU7x, in the roles and layouts of the validation
entries (``validation/``). Every other engine keeps main's behaviour.

- ``prefix_match_unit``: 128 tokens on a prefill (``kv_producer``) leg
  without prefill or decode context parallelism (the entries' PP8 prefill
  legs). Every other engine keeps the unit unset, so a PCP prefill leg
  resolves its hash block size from its KV cache groups.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax.experimental.pallas import tpu as pltpu
from vllm.model_executor.models.config import Qwen3_5ForConditionalGenerationConfig

from vllm_torchtpu import additional_config_sections, tpu_info
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5 import settings

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


# The defaults were measured for this checkpoint shape (Qwen3.5-397B-A17B's
# text config) on TPU7x devices.
_CALIBRATED_SHAPE = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
_CALIBRATED_CHIP = pltpu.ChipVersion.TPU_7X.value
# The few-token MoE kernel's row cap, in rows per MoE call across the node,
# per expert-parallel size it was measured at: EP8, the decode legs' size.
_MOE_LOWTOK_MAX_TOKENS_BY_EP = {8: 448}


def _chip_family() -> str | None:
    """This host's TPU chip (the ``pltpu.ChipVersion`` value, "7x" for
    TPU7x), or None when its accelerator type is unset or unrecognized.
    Never claims the chips."""
    chip_version = tpu_info.find_chip_version()
    return None if chip_version is None else chip_version.value


def _is_calibrated(model_config) -> bool:
    """Whether the defaults were measured for this checkpoint and device:
    the calibrated checkpoint shape on a TPU7x device. Any other shape, a
    smaller device or an unknown device keeps main's behaviour."""
    text = getattr(model_config, "hf_text_config", None)
    for key, value in _CALIBRATED_SHAPE.items():
        if getattr(text, key, None) != value:
            return False
    return _chip_family() == _CALIBRATED_CHIP


def _apply_prefix_match_unit(vllm_config: VllmConfig, calibrated: bool) -> None:
    # Only a prefill (kv_producer) leg: its prefix hits can then land on any
    # 128-token boundary inside its large blocks (2176 tokens on the
    # validation entries' prefill legs). A decode leg and a mixed engine keep
    # vLLM's default.
    kv_cfg = vllm_config.kv_transfer_config
    if kv_cfg is None or kv_cfg.kv_role != "kv_producer":
        return
    cache_config = vllm_config.cache_config
    if cache_config.prefix_match_unit is not None:
        return
    # The measured prefill legs ran PP8 without context parallelism. With the
    # unit unset, a PCP or DCP leg resolves its hash block size from its KV
    # cache groups (the platform's PCP and DCP block-size patches).
    parallel_config = vllm_config.parallel_config
    pcp = parallel_config.prefill_context_parallel_size
    dcp = parallel_config.decode_context_parallel_size
    if pcp != 1 or dcp != 1 or not calibrated:
        logger.info(
            "Qwen3.5 prefix_match_unit left unset on this prefill leg: the "
            "128-token unit was measured for Qwen3.5-397B-A17B on TPU7x "
            "without context parallelism (this leg: calibrated checkpoint and "
            "device=%s, pcp=%d, dcp=%d).",
            calibrated,
            pcp,
            dcp,
        )
        return
    cache_config.prefix_match_unit = 128


def is_measured_target(model_config) -> bool:
    """Whether this engine serves the checkpoint and device the Qwen3.5 PD
    stack's kernel levers were measured on: a Qwen3.5 architecture
    (``settings.is_qwen3_5``) with the calibrated checkpoint shape on TPU7x
    (``_is_calibrated``, Qwen3.5-397B-A17B). The kernel numerics below and the
    few-token MoE kernel's row caps apply only there.

    Any other Qwen3.5 checkpoint (main's CI model, Qwen3.5-35B-A3B, among
    them) or device keeps main's arithmetic and code: those levers change the
    last bits of the forward pass, which is not a free choice where they were
    not measured."""
    if not settings.is_qwen3_5(model_config):
        return False
    if _is_calibrated(model_config):
        return True
    logger.info_once(
        "Qwen3.5 kernel levers (reciprocal-scale quantize, tuned and streamed "
        "FP8 MoE grouped matmul, few-token MoE kernel) left at main's "
        "arithmetic: they were measured for Qwen3.5-397B-A17B on TPU7x only."
    )
    return False


def apply_kernel_numerics(model_config) -> bool:
    """Qwen3.5's kernel numerics and code paths where they were measured
    (``is_measured_target``), in every process that loads the model.

    The Qwen3.5 PD stack was tuned and evaluated with the quantize helpers'
    reciprocal scale (kernels/quantized_matmul/util.RECIPROCAL_SCALE), and
    the fused MoE op's grouped matmul schedule (layers/core/fused_moe_gmm's
    set_gmm_fp8_moe_schedule): gmm_v2's streamed whole-expert slabs and its
    tuned FP8 MoE tiling and rhs-scale hoist. All are off by default; turn
    them on before the model's kernels are traced and its MoE ops built.
    Other models keep main's arithmetic and code. Returns False without a
    model config and for any model other than the measured target: the patch
    registry marks a patch done by its target, not by model, so a later load
    of the measured target in the same process still turns them on. Returns
    True once they are on.
    """
    if not is_measured_target(model_config):
        return False
    from vllm_torchtpu.kernels.quantized_matmul import util
    from vllm_torchtpu.layers.core import fused_moe_gmm

    util.set_reciprocal_scale(True)
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=True, tuned_fp8_moe=True)
    fused_moe_gmm.set_lowtok_row_caps(_MOE_LOWTOK_MAX_TOKENS_BY_EP)
    return True


def apply_serving_defaults(vllm_config: VllmConfig) -> None:
    """Fill the Qwen3.5 TPU serving defaults the user did not set."""
    calibrated = _is_calibrated(vllm_config.model_config)
    _apply_prefix_match_unit(vllm_config, calibrated)


class TPUQwen35MoeConfig(Qwen3_5ForConditionalGenerationConfig):
    """vLLM's Qwen3.5 checks, the Qwen3.5 settings, and the TPU defaults."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        # Fails at engine start on a qwen3_5 or tpu_* section this build does
        # not read, so a Qwen3.5 deployment never runs silently without it.
        additional_config_sections.check(vllm_config.additional_config)
        # Fails at engine start on an unknown setting or a wrongly typed value.
        settings.get(vllm_config)
        apply_serving_defaults(vllm_config)
