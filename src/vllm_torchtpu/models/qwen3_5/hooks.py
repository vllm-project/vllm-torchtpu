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
"""The Qwen3.5 config hook: vLLM's Qwen3.5 checks and the Qwen3.5 settings.

``TPUQwen35MoeConfig`` is registered in vLLM's ``MODELS_CONFIG_MAP`` for the
architectures in ``settings.ARCHITECTURES``, so vLLM calls it from
``VllmConfig.__post_init__`` (before the platform's
``check_and_update_config``) for those models only. It keeps vLLM's own
Qwen3.5 checks and validates ``additional_config["qwen3_5"]``. Engines of
other architectures get none of this.

It sets no serving default, so every Qwen3.5 engine keeps main's values. A
default measured for this model is added here by the change that measured
it, and fills only a value the user left unset.

- The fused q/k norm + rope (setting ``fused_qk_norm_rope``): when the
  setting is unset, on exactly the validation entries' legs
  (:func:`is_fused_kernel_leg`) and off on every other engine.

- The fused GDN gated norm + FP8 output projection (setting
  ``fused_gdn_norm_quant``): when the setting is unset, on exactly the
  validation entries' legs and off on every other engine and on any engine
  with LoRA.

The kernel settings measured for Qwen3.5-397B-A17B on TPU7x (the quantize
helpers' reciprocal scale, the FP8 MoE grouped matmul's schedule and the
few-token MoE kernel's row cap) are set by rule on that checkpoint and
device, before the model's kernels are traced
(:func:`apply_kernel_numerics`); every other engine keeps main's.

The patches the Qwen3.5 kernels need are registered in ``patch_registry``
from here as well (:func:`maybe_install_fused_qk_norm_rope`,
:func:`maybe_install_fused_gdn_norm_quant`), and so is the fused kernels'
entry in the TPU compile-cache key (:func:`fused_kernel_cache_factors`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax.experimental.pallas import tpu as pltpu
from vllm.model_executor.models.config import Qwen3_5ForConditionalGenerationConfig

from vllm_torchtpu import tpu_info
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5 import settings

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


# The fused kernels' defaults were measured for this checkpoint shape
# (Qwen3.5-397B-A17B's text config) on TPU7x devices.
_CALIBRATED_SHAPE = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
_CALIBRATED_CHIP = pltpu.ChipVersion.TPU_7X
# The few-token MoE kernel's row cap, in rows per MoE call across the node,
# per expert-parallel size it was measured at: EP8, the decode legs' size.
_MOE_LOWTOK_MAX_TOKENS_BY_EP = {8: 448}


def _is_calibrated(model_config) -> bool:
    """Whether the defaults were measured for this checkpoint and device:
    the calibrated checkpoint shape on a TPU7x device. Any other shape, a
    smaller device or an unknown device keeps main's behaviour.

    The device is the chip ``tpu_info`` names for the accelerator type,
    read without claiming the chips. An unset or unrecognized type is not
    TPU7x: ``parse_chip_version`` raises for it, where ``get_chip_version``
    would fall back to TPU7x."""
    text = getattr(model_config, "hf_text_config", None)
    for key, value in _CALIBRATED_SHAPE.items():
        if getattr(text, key, None) != value:
            return False
    try:
        chip = tpu_info.parse_chip_version(tpu_info.get_tpu_type() or "")
    except ValueError:
        return False
    return chip == _CALIBRATED_CHIP


# The (tensor, decode context) parallel sizes of the validation entries'
# decode legs: DP4 x TP2, and TP8 with DCP4.
_FUSED_KERNEL_DECODE_LAYOUTS = frozenset({(2, 1), (8, 4)})


def is_fused_kernel_leg(vllm_config: VllmConfig) -> bool:
    """Whether the engine is a leg of the validation entries, where the fused
    Qwen3.5 kernels ran: Qwen3.5-397B-A17B on TPU7x (:func:`_is_calibrated`),
    either a prefill leg (``kv_producer``) at TP1 without prefill or decode
    context parallelism (the entries' PP8 x TP1 legs) or a decode leg
    (``kv_consumer``) at TP2 without decode context parallelism or at TP8
    with DCP4. Every other engine, main's C1 (TP1 x DP8, not disaggregated)
    and C3 (a PCP8 prefill leg and a TP1 x DP8 decode leg) among them, is
    not. The layout is checked before the checkpoint and the device."""
    parallel = vllm_config.parallel_config
    kv_cfg = vllm_config.kv_transfer_config
    role = None if kv_cfg is None else kv_cfg.kv_role
    layout = (parallel.tensor_parallel_size, parallel.decode_context_parallel_size)
    if parallel.prefill_context_parallel_size != 1:
        return False
    if role == "kv_producer":
        measured_layout = layout == (1, 1)
    elif role == "kv_consumer":
        measured_layout = layout in _FUSED_KERNEL_DECODE_LAYOUTS
    else:
        measured_layout = False
    return (
        measured_layout
        and settings.is_qwen3_5(vllm_config.model_config)
        and _is_calibrated(vllm_config.model_config)
    )


def _fused_kernel_on(
    vllm_config: VllmConfig,
    chosen: bool | None,
    setting: str,
    kernel: str,
    log: bool = True,
) -> bool:
    """A fused kernel's setting (``chosen``, named ``setting``) when the user
    set it, else whether the engine is one of the validation entries' legs
    (:func:`is_fused_kernel_leg`). ``log=False`` skips the log line that says
    the default leaves the kernel off."""
    if chosen is not None:
        return chosen
    if is_fused_kernel_leg(vllm_config):
        return True
    if log and settings.is_qwen3_5(vllm_config.model_config):
        logger.info_once(
            "Qwen3.5 %s off: by default it runs only on the validation "
            "entries' legs (Qwen3.5-397B-A17B on TPU7x: prefill legs at TP1 "
            "without context parallelism, decode legs at TP2, or at TP8 with "
            'DCP4). Set additional_config {"%s": {"%s": true}} to run it.',
            kernel,
            settings.SECTION,
            setting,
        )
    return False


def fused_qk_norm_rope(vllm_config: VllmConfig, log: bool = True) -> bool:
    """Whether the engine runs the fused q/k norm + rope (setting
    ``fused_qk_norm_rope``; unset: :func:`is_fused_kernel_leg`)."""
    return _fused_kernel_on(
        vllm_config,
        settings.get(vllm_config).fused_qk_norm_rope,
        "fused_qk_norm_rope",
        "fused q/k norm + rope",
        log,
    )


def fused_kernel_cache_factors(vllm_config: VllmConfig) -> dict[str, bool]:
    """The fused kernels' on/off decisions for this engine, for the TPU
    compile-cache key. Each decision is taken outside tracing: an attention
    layer's when it is built (:func:`fused_qk_norm_rope`), the GDN layers'
    when vLLM's loader finishes the model (:func:`fused_gdn_norm_quant`, in
    ``ops/gated_norm_quant_op.route_loaded_model``). The traced program
    depends on them while neither the config hash nor the traced files show
    them. Empty for other models.

    :func:`maybe_install_fused_qk_norm_rope` and
    :func:`maybe_install_fused_gdn_norm_quant` both register it with
    ``register_compile_cache_key`` (the same owner and function, so the second
    registration is a no-op), so it lands under ``model:qwen3_5`` in the key
    of a process that serves Qwen3.5, and in no other."""
    if not settings.is_qwen3_5(vllm_config.model_config):
        return {}
    return {
        "fused_gdn_norm_quant": fused_gdn_norm_quant(vllm_config, log=False),
        "fused_qk_norm_rope": fused_qk_norm_rope(vllm_config, log=False),
    }


def maybe_install_fused_qk_norm_rope(model_config) -> bool | None:
    """Wrap ``Qwen3NextAttention`` for the fused q/k norm + rope
    (``ops/fused_qk_norm_rope.install``) in a Qwen3.5 engine. The wrapper is
    inert until a layer is built in an engine where :func:`fused_qk_norm_rope`
    holds; it reads that from the engine's config when the layer is built.
    Also adds the fused kernels' decisions (:func:`fused_kernel_cache_factors`)
    to the compile-cache key with ``register_compile_cache_key``: the patch
    runs at platform activation and at model load, so in every process that
    compiles and before its first compile.

    Registered as a model-specific patch (``patch_registry``). Returns False
    until a Qwen3.5 model config is available, so other models, Qwen3-Next
    (which shares ``Qwen3NextAttention``) among them, never install it and
    their compile-cache keys carry no Qwen3.5 entry.
    """
    if getattr(model_config, "architectures", None) is None:
        return False
    if not settings.is_qwen3_5(model_config):
        return False
    # Imported here: the bridge imports this module for the rule, and the
    # compiler imports torch_tpu's compile backend, which no other code here
    # needs.
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key
    from vllm_torchtpu.models.qwen3_5.ops import fused_qk_norm_rope as bridge

    register_compile_cache_key("qwen3_5", env_factors=fused_kernel_cache_factors)
    bridge.install()
    return None


def _refuse_fused_gdn_norm_quant_with_lora(
    vllm_config: VllmConfig, chosen: bool | None
) -> None:
    """Refuse ``fused_gdn_norm_quant: true`` on an engine with LoRA: the fused
    gated norm hands ``out_proj`` its rows already quantized to FP8, and the
    LoRA layer vLLM wraps around ``out_proj`` after loading needs the
    unquantized rows (vLLM's LoRA layers declare
    ``requires_unquantized_input``). The config hook calls this at engine
    start."""
    if chosen and vllm_config.lora_config is not None:
        raise ValueError(
            f"additional_config[{settings.SECTION!r}]"
            "['fused_gdn_norm_quant'] is true, but the engine serves LoRA "
            "adapters: the fused GDN gated norm hands out_proj FP8 rows, "
            "which a LoRA adapter on out_proj cannot read. Unset it or "
            "serve without LoRA."
        )


def fused_gdn_norm_quant(vllm_config: VllmConfig, log: bool = True) -> bool:
    """Whether the engine runs the fused GDN gated norm + FP8 output
    projection (setting ``fused_gdn_norm_quant``; unset:
    :func:`is_fused_kernel_leg`). An engine with LoRA does not: unset, the
    setting is then off; set to true, it is refused
    (:func:`_refuse_fused_gdn_norm_quant_with_lora`, at engine start).
    ``log=False`` skips the log lines that say the kernel is off."""
    chosen = settings.get(vllm_config).fused_gdn_norm_quant
    _refuse_fused_gdn_norm_quant_with_lora(vllm_config, chosen)
    if vllm_config.lora_config is not None:
        if log and chosen is None and settings.is_qwen3_5(vllm_config.model_config):
            logger.info_once(
                "Qwen3.5 fused GDN gated norm + FP8 output projection off: the "
                "engine serves LoRA adapters, which cannot read the fused gated "
                "norm's FP8 rows."
            )
        return False
    return _fused_kernel_on(
        vllm_config,
        chosen,
        "fused_gdn_norm_quant",
        "fused GDN gated norm + FP8 output projection",
        log,
    )


def maybe_install_fused_gdn_norm_quant(model_config) -> bool | None:
    """Wrap vLLM's post-load processing for the fused GDN gated norm + FP8
    output projection (``ops/gated_norm_quant_op.install_after_loading``) in
    a Qwen3.5 engine. The wrapper is inert unless :func:`fused_gdn_norm_quant`
    holds for the engine config a model is loaded under. Also adds the fused
    kernels' decisions (:func:`fused_kernel_cache_factors`, which holds this
    kernel's) to the compile-cache key with ``register_compile_cache_key``, as
    :func:`maybe_install_fused_qk_norm_rope` does, so this kernel's decision
    is in the key whichever of the two patches runs first.

    Registered as a model-specific patch (``patch_registry``). Returns False
    until a Qwen3.5 model config is available, so other models, Qwen3-Next
    (which shares the GDN layer class) among them, never install it and their
    compile-cache keys carry no Qwen3.5 entry.
    """
    if getattr(model_config, "architectures", None) is None:
        return False
    if not settings.is_qwen3_5(model_config):
        return False
    # Imported here: the bridge imports this module for the rule, and the
    # compiler imports torch_tpu's compile backend, which no other code here
    # needs.
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key
    from vllm_torchtpu.models.qwen3_5.ops import gated_norm_quant_op as bridge

    register_compile_cache_key("qwen3_5", env_factors=fused_kernel_cache_factors)
    bridge.install_after_loading()
    return None


def is_measured_target(model_config) -> bool:
    """Whether this engine is a Qwen3.5 architecture with Qwen3.5-397B-A17B's
    checkpoint shape on TPU7x (``_is_calibrated``), where the kernel settings
    below were measured; any other checkpoint or device keeps main's."""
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
    """Turns on the measured kernel settings (docs/user_guide/parallelism.md)
    where they were measured (``is_measured_target``), before the model's
    kernels are traced and its MoE ops built. Returns False, leaving the patch
    pending, without a model config or for another model: the patch registry
    marks a patch done by its target, so a later load of the measured target
    in the process still takes them."""
    if not is_measured_target(model_config):
        return False
    # Imported where the rule applies, not at the module top: every vLLM
    # process imports this module through the general plugin
    # (register_models), and only the measured target needs these kernels.
    from vllm_torchtpu.kernels.quantized_matmul import util
    from vllm_torchtpu.layers.core import fused_moe_gmm

    util.set_reciprocal_scale(True)
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=True, tuned_fp8_moe=True)
    fused_moe_gmm.set_lowtok_row_caps(_MOE_LOWTOK_MAX_TOKENS_BY_EP)
    return True


class TPUQwen35MoeConfig(Qwen3_5ForConditionalGenerationConfig):
    """vLLM's Qwen3.5 checks and the Qwen3.5 settings."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        # Fails at engine start on an unknown setting or a wrongly typed value,
        # and on a setting that cannot run on this engine.
        qwen3_5_settings = settings.get(vllm_config)
        _refuse_fused_gdn_norm_quant_with_lora(
            vllm_config, qwen3_5_settings.fused_gdn_norm_quant
        )
