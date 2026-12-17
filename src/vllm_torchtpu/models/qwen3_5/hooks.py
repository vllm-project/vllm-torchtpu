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

A default measured for this model is added here by the change that
measured it, and fills only a value the user left unset
(:func:`apply_serving_defaults`); every other value keeps main's.

- The fused q/k norm + rope (setting ``fused_qk_norm_rope``): when the
  setting is unset, on exactly the validation entries' legs
  (:func:`is_fused_kernel_leg`) and off on every other engine.

- The fused GDN gated norm + FP8 output projection (setting
  ``fused_gdn_norm_quant``): when the setting is unset, on exactly the
  validation entries' legs and off on every other engine and on any engine
  with LoRA.

- The MTP draft path (``additional_config["tpu_draft_path"]``,
  ``spec_decode/draft_path_options.py``): greedy top tokens, fast token
  substitution and the fused MTP draft loop, for an MTP draft of the
  Qwen3.5-397B-A17B checkpoint shape on TPU7x (:func:`mtp_draft_path`),
  written into the keys of the section the user left unset. The condition
  reads only the checkpoint shape and the chip, not the role or the layout.
  On such an engine with ``max_num_seqs == 1`` the runner's batch-1 decode
  carry (``decode_carry``) is written the same way.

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
from vllm_torchtpu.spec_decode import draft_path_options

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


# The fused kernels' defaults were measured for this checkpoint shape
# (Qwen3.5-397B-A17B's text config) on TPU7x devices.
_CALIBRATED_SHAPE = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
_CALIBRATED_CHIP = pltpu.ChipVersion.TPU_7X


def _calibrated_chip_known() -> bool | None:
    """Whether this host's TPU chip is the calibrated one (TPU7x), read from
    the accelerator type without claiming the chips; None when the type is
    unset or not recognized."""
    try:
        chip = tpu_info.parse_chip_version(tpu_info.get_tpu_type() or "")
    except ValueError:
        return None
    return chip == _CALIBRATED_CHIP


def _has_calibrated_shape(model_config) -> bool:
    """Whether the checkpoint has the calibrated shape (Qwen3.5-397B-A17B's
    text config), whatever the device."""
    text = getattr(model_config, "hf_text_config", None)
    return all(getattr(text, k, None) == v for k, v in _CALIBRATED_SHAPE.items())


def _is_calibrated(model_config) -> bool:
    """Whether the defaults were measured for this checkpoint and device:
    the calibrated checkpoint shape on a TPU7x device. Any other shape, a
    smaller device or an unknown device keeps main's behaviour.

    The device is the chip ``tpu_info`` names for the accelerator type,
    read without claiming the chips. An unset or unrecognized type is not
    TPU7x: ``parse_chip_version`` raises for it, where ``get_chip_version``
    would fall back to TPU7x."""
    return _has_calibrated_shape(model_config) and bool(_calibrated_chip_known())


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


def mtp_draft_path(vllm_config: VllmConfig) -> bool:
    """Whether the engine takes Qwen3.5's draft-path defaults: a Qwen3.5
    target with an MTP draft, of the checkpoint shape and on the device they
    were validated on (:func:`_is_calibrated`)."""
    spec = vllm_config.speculative_config
    model_config = vllm_config.model_config
    if (
        spec is None
        or spec.method != "mtp"
        or not settings.is_qwen3_5(model_config)
        or not _has_calibrated_shape(model_config)
    ):
        return False
    on_chip = _calibrated_chip_known()
    if on_chip is None:
        logger.warning_once(
            "Qwen3.5 MTP: this checkpoint's draft-path defaults were validated "
            "on TPU7x, but this host's TPU chip is unknown (is "
            "TPU_ACCELERATOR_TYPE set?), so they stay off."
        )
    return bool(on_chip)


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


# The draft-path programs an MTP draft of the calibrated checkpoint runs by
# default (spec_decode/draft_path_options.py).
_MTP_DRAFT_PATH_DEFAULTS = {
    "fast_token_substitution": True,
    "fused_draft_loop": True,
    "greedy_top_tokens": True,
}


def _refuse_conflicting_target_head_settings(vllm_config: VllmConfig) -> None:
    """The setting ``quantize_target_lm_head`` and the section's key of that
    name, when the user set both, must agree: the setting only fills the key,
    so a disagreeing key would otherwise win without a word.

    Raises:
      ValueError: both are set and differ.
    """
    additional = vllm_config.additional_config
    if not isinstance(additional, dict):
        return
    setting = additional.get(settings.SECTION)
    section = additional.get(draft_path_options.SECTION)
    key = "quantize_target_lm_head"
    if (
        isinstance(setting, dict)
        and isinstance(section, dict)
        and key in setting
        and key in section
        and setting[key] != section[key]
    ):
        raise ValueError(
            f"additional_config[{settings.SECTION!r}][{key!r}] is "
            f"{setting[key]!r} but additional_config"
            f"[{draft_path_options.SECTION!r}][{key!r}] is {section[key]!r}; "
            "set one of them, or the same value in both."
        )


def apply_serving_defaults(vllm_config: VllmConfig) -> None:
    """Write the Qwen3.5 serving defaults into the keys the user left unset
    in ``tpu_draft_path``: the draft-path programs where
    :func:`mtp_draft_path` holds (and the decode carry when the engine also
    runs one sequence at a time), and the setting
    ``quantize_target_lm_head`` as the runner's field of that name. Runs when
    the engine's config is built, before it is hashed and sent to the
    workers, so every process reads the same section.

    Raises:
      ValueError: the setting and the section's key disagree.
    """
    _refuse_conflicting_target_head_settings(vllm_config)
    if mtp_draft_path(vllm_config):
        draft_path_options.fill_unset(vllm_config, _MTP_DRAFT_PATH_DEFAULTS)
        # Batch-1 decode only, the configuration the carry was measured on;
        # an engine with more sequences gets no key, so its section is as
        # before.
        if vllm_config.scheduler_config.max_num_seqs == 1:
            draft_path_options.fill_unset(vllm_config, {"decode_carry": True})
    if settings.get(vllm_config).quantize_target_lm_head:
        draft_path_options.fill_unset(vllm_config, {"quantize_target_lm_head": True})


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
        apply_serving_defaults(vllm_config)
