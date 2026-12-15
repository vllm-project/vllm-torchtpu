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

The patches the Qwen3.5 kernels need are registered in ``patch_registry``
from here as well (:func:`maybe_install_fused_qk_norm_rope`), and so is the
fused kernels' entry in the TPU compile-cache key
(:func:`fused_kernel_cache_factors`).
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
    compile-cache key. Each layer takes its decision when it is built, outside
    tracing, so the traced program depends on it while neither the config
    hash nor the traced files show it. Empty for other models.

    :func:`maybe_install_fused_qk_norm_rope` registers it with
    ``register_compile_cache_key``, so it lands under ``model:qwen3_5`` in the
    key of a process that serves Qwen3.5, and in no other."""
    if not settings.is_qwen3_5(vllm_config.model_config):
        return {}
    return {"fused_qk_norm_rope": fused_qk_norm_rope(vllm_config, log=False)}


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


class TPUQwen35MoeConfig(Qwen3_5ForConditionalGenerationConfig):
    """vLLM's Qwen3.5 checks and the Qwen3.5 settings."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        # Fails at engine start on an unknown setting or a wrongly typed value.
        settings.get(vllm_config)
