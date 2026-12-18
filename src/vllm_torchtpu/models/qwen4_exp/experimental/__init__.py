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
# pyrefly: ignore-errors
"""Experimental-tier Qwen3.8-Flash-Next: a model directory of its own.

The tier only adds registry entries under its own names; it never replaces
core's. A config selects it with
``--hf-overrides '{"architectures": ["Qwen4ExpExperimentalForCausalLM"]}'``
and a model plan (``--additional-config '{"model_plan": {...}}'``, see `plan`).

`register()` and `shared_features()` import nothing from the tier: models are
named by "module:Class" path and the hooks import the tier on first use.
"""

from vllm_torchtpu.models.qwen4_exp import QWEN4_MOE_ARCHITECTURES

# Core's architectures (`models/vllm.register_models()`), whose checkpoints
# the tier serves under its own name.
CORE_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    *QWEN4_MOE_ARCHITECTURES,
)
ARCHITECTURES = ("Qwen4ExpExperimentalForCausalLM",)
# vLLM's draft architecture for any qwen4_exp target
# (`SpeculativeConfig.hf_config_override`), and the tier's own draft name.
CORE_MTP_ARCHITECTURE = "Qwen4ExpMTP"
MTP_ARCHITECTURE = "Qwen4ExpExperimentalMTP"

_PACKAGE = "vllm_torchtpu.models.qwen4_exp.experimental"
_MODEL = f"{_PACKAGE}.model:Qwen4ExpForCausalLM"
_MTP_MODEL = f"{_PACKAGE}.mtp:Qwen4ExpMTP"
# `plan.PLAN_KEY`, named here so that register() imports nothing.
_PLAN_KEY = "model_plan"
_SELECT = (
    f'--hf-overrides \'{{"architectures": ["{ARCHITECTURES[0]}"]}}\' '
    f'--additional-config \'{{"{_PLAN_KEY}": {{"profile": "<name>"}}}}\''
)


def _has_plan(vllm_config) -> bool:
    additional = vllm_config.additional_config
    return isinstance(additional, dict) and additional.get(_PLAN_KEY) is not None


def serves(vllm_config) -> bool:
    """The tier's architecture with a model plan. False for a VllmConfig with
    no model (`patch_registry` platform activation can pass one)."""
    model_config = vllm_config.model_config
    return (
        model_config is not None
        and model_config.architecture in ARCHITECTURES
        and _has_plan(vllm_config)
    )


def _verify_and_update_config(vllm_config) -> None:
    if not serves(vllm_config):
        raise ValueError(
            f"{ARCHITECTURES[0]} needs a model plan: {_SELECT}. Drop the "
            "architecture override to serve core qwen4_exp."
        )
    _retarget_mtp_draft(vllm_config)
    _share_cores_engram_entry()
    from vllm_torchtpu.models.qwen4_exp.experimental.config import (
        TPUQwen4ExpConfig,
    )

    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def _retarget_mtp_draft(vllm_config) -> None:
    """Point a draft that vLLM resolved to core's ``Qwen4ExpMTP`` at the
    tier's ``Qwen4ExpExperimentalMTP``.

    vLLM builds the draft model config from the checkpoint's model type, and a
    dict ``--hf-overrides`` does not reach it, so the draft is always core's
    name. `SpeculativeConfig.update_arch_` re-resolves the draft's model info
    after the rename; the draft hf_config is its own object, so the target
    keeps its architecture."""
    spec = vllm_config.speculative_config
    if spec is None or spec.draft_model_config is None:
        return
    draft = spec.draft_model_config
    archs = list(draft.hf_config.architectures or [])
    if draft is vllm_config.model_config or CORE_MTP_ARCHITECTURE not in archs:
        return
    draft.hf_config.architectures = [
        MTP_ARCHITECTURE if a == CORE_MTP_ARCHITECTURE else a for a in archs
    ]
    spec.update_arch_()


def _share_cores_engram_entry() -> None:
    """vLLM keys its n-gram (PLE) layer table on the architecture name and
    resolves ``vllm_config.engram_config`` from it right after the config
    hooks. Giving the tier's name core's entry gets the same EngramConfig
    default and checks as core's name; an EngramConfig the hook set itself
    would fail vLLM's check, which reads the same table."""
    # TODO: drop once vLLM keys the table on the model type.
    from vllm.config import engram

    for arch in ARCHITECTURES:
        engram._NGRAM_LAYER_FIELDS[arch] = engram._NGRAM_LAYER_FIELDS[
            CORE_ARCHITECTURES[0]
        ]


def _make_adapter(runner):
    from vllm_torchtpu.models.qwen4_exp.experimental.hooks import make_adapter

    return make_adapter(runner)


def _setup_runner(vllm_config) -> None:
    from vllm_torchtpu.models.qwen4_exp.experimental.hooks import setup_runner

    setup_runner(vllm_config)


def register() -> None:
    """Add the tier's architecture, config hook, MTP draft and model adapter;
    core's entries stay as they are."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    class TPUQwen4ExpExperimentalConfigHook(VerifyAndUpdateConfig):
        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            _verify_and_update_config(vllm_config)

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
        MODELS_CONFIG_MAP[arch] = TPUQwen4ExpExperimentalConfigHook
    ModelRegistry.register_model(MTP_ARCHITECTURE, _MTP_MODEL)
    register_model_adapter(ARCHITECTURES, _make_adapter, setup=_setup_runner)
    # Wraps six BlockTable mutators to count changes, only for a config the
    # tier serves.
    # TODO: remove once the in-tree BlockTable
    # (runner/vllm_v1/worker/block_table.py) keeps a per-table version.
    patch_registry.register_patch(
        patch_registry.Patch(
            f"{_PACKAGE}.patch:maybe_patch_block_table_version",
            ("platform_activation", "model_load"),
            vllm_config=True,
        )
    )


def shared_features(vllm_config) -> dict:
    """The default-off shared features (`vllm_torchtpu.model_features`) the
    plan's profile turns on, for a config the tier serves.

    `model_features.configure` calls it for every served config, so it also
    rejects a model plan on core's architecture, which core would ignore."""
    arch = vllm_config.model_config.architecture
    if arch in CORE_ARCHITECTURES and _has_plan(vllm_config):
        raise ValueError(
            f"{arch} ignores {_PLAN_KEY}: core qwen4_exp serves it. Select the "
            f"experimental tier with {_SELECT}."
        )
    if not serves(vllm_config):
        return {}
    from vllm_torchtpu.models.qwen4_exp.experimental.plan import (
        shared_features as plan_shared_features,
    )

    return plan_shared_features(vllm_config)
