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
"""Experimental-tier Qwen3.8-Flash-Next model-owned kernels and ops.

Model-owned kernels, ops and layers. It is its own model directory (listed in
`models.MODEL_DIRECTORIES` as `qwen4_exp.experimental`; core `models/qwen4_exp`
is not listed and keeps its registration in `models/vllm.register_models()`),
and it is opt-in: it serves the Qwen4Exp architectures only for a config that
names a model plan
(``--additional-config '{"model_plan": {"profile": "<name>"}}'``, see `plan`).
Without one, core `models/qwen4_exp` serves them as before and nothing here
is imported.

Kept import-free (the model directory contract): `register()` names the MTP
draft by its "module:Class" path and registers a config hook and the model
adapter through functions that import the tier on first use. The config hook,
for a config with a model plan, registers the tier's model by path and runs
the tier's config hook; otherwise it runs the core config hook. The runner
setup does the same registration in each worker before the model loads, then
registers the rest (`hooks.register_runtime`).
"""

ARCHITECTURES = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")

_PACKAGE = "vllm_torchtpu.models.qwen4_exp.experimental"
_MODEL = f"{_PACKAGE}.model:Qwen4ExpForCausalLM"
_MTP_MODEL = f"{_PACKAGE}.mtp:Qwen4ExpMTP"
# `plan.PLAN_KEY`, named here so that register() imports nothing.
_PLAN_KEY = "model_plan"


def serves(vllm_config) -> bool:
    """Whether the tier serves `vllm_config`: a Qwen4Exp architecture with a
    model plan in ``additional_config``."""
    if vllm_config.model_config.architecture not in ARCHITECTURES:
        return False
    additional = vllm_config.additional_config
    return isinstance(additional, dict) and _PLAN_KEY in additional


def _register_models(tier: bool) -> None:
    """Serve the Qwen4Exp architectures in this process with the tier's model
    (``tier``, replacing the core registration) or with core's again.

    The registry is process-wide, so a config without a model plan puts core
    back: a later engine in the same process (offline `LLM`, tests) must not
    load the tier's model left by an earlier config with a plan.

    vLLM inspected the core class when it built the model config; the two
    classes differ there only in ``requires_raw_input_tokens``, which nothing
    reads (`test_tier_model_has_the_core_model_interfaces`).
    """
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu.models.vllm import _QWEN4_EXP_MODEL

    # The released checkpoint declares the vision-language arch; serve it with
    # the text-only model.
    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL if tier else _QWEN4_EXP_MODEL)


def _verify_and_update_config(vllm_config) -> None:
    """The config hook: the tier's for a config it serves, else core's."""
    if not serves(vllm_config):
        _register_models(tier=False)
        from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig

        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)
        return
    if vllm_config.speculative_config is not None:
        # The tier's MTP draft (`mtp.Qwen4ExpMTP`) normalizes the target's
        # hc_count * H wide hidden state, which only this directory's draft
        # proposer hands it; the shared Eagle3Proposer hands it the H wide
        # one. The draft proposer hook (#3380) and the registration on it
        # (#3218) bring that proposer back.
        raise NotImplementedError(
            "Qwen4Exp with a model plan does not support speculative decoding "
            "yet: its MTP draft needs this model directory's draft proposer. "
            "Drop the speculative config or the model plan."
        )
    _register_models(tier=True)
    from vllm_torchtpu.models.qwen4_exp.experimental.config import (
        TPUQwen4ExpConfig,
    )

    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def _make_adapter(runner):
    """The tier's model adapter (inputs, cache, runner hooks), or None (the
    stock runner path, as core serves it) without a model plan."""
    if not serves(runner.vllm_config):
        return None
    from vllm_torchtpu.models.qwen4_exp.experimental.hooks import make_adapter

    return make_adapter(runner)


def _setup_runner(vllm_config) -> None:
    """For a config with a model plan: register the tier's model in this
    worker, bind the plan and register the runtime extensions, before the
    runner builds. Without one, core's model (`_register_models`)."""
    if not serves(vllm_config):
        _register_models(tier=False)
        return
    _register_models(tier=True)
    from vllm_torchtpu.models.qwen4_exp.experimental.hooks import setup_runner

    setup_runner(vllm_config)


def register() -> None:
    """Register the Qwen4Exp config hook, the MTP draft architecture and the
    model adapter; the tier's model is registered only for a config with a
    model plan."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    class TPUQwen4ExpConfigHook(VerifyAndUpdateConfig):
        """The tier's config hook with a model plan, core's without."""

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            _verify_and_update_config(vllm_config)

    for arch in ARCHITECTURES:
        MODELS_CONFIG_MAP[arch] = TPUQwen4ExpConfigHook
    # Upstream's speculative config maps qwen4_exp to this MTP architecture.
    # Registered up front, since vLLM inspects the draft class before any
    # config hook runs; core qwen4_exp rejects speculative decoding, and so
    # does the tier's config hook until the draft proposer hook (#3380, #3218).
    ModelRegistry.register_model("Qwen4ExpMTP", _MTP_MODEL)
    # The stock runner takes the tier's adapter for these architectures when
    # the config names a model plan.
    register_model_adapter(ARCHITECTURES, _make_adapter, setup=_setup_runner)


def shared_features(vllm_config) -> dict:
    """The default-off shared features (`vllm_torchtpu.model_features`) the
    served profile turns on, for a config the tier serves only; the profile
    is read lazily from the tier's model plan."""
    if not serves(vllm_config):
        return {}
    from vllm_torchtpu.models.qwen4_exp.experimental.plan import (
        shared_features as plan_shared_features,
    )

    return plan_shared_features(vllm_config)
