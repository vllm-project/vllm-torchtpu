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
"""models/qwen4_exp/experimental register(): the tier is its own model
directory and only adds registry entries under its own names; core's Qwen4Exp
entries stay as they are."""

import dataclasses
from types import SimpleNamespace
from unittest import mock

import pytest
from transformers import Qwen4ExpConfig
from vllm.config import ModelConfig
from vllm.model_executor.model_loader import utils as loader_utils
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

import vllm_torchtpu.models.qwen4_exp.experimental as pkg
from tests.models.test_model_directories import _check_import_free
from vllm_torchtpu import model_features, models, patch_registry
from vllm_torchtpu.gdn_pool_layout import POOLED_GDN_ARCHITECTURES
from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.profiles import (
    DEFAULT_PROFILE,
    PROFILES,
)
from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.runner import model_adapters

_CORE_ARCHS = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")
_ARCH = "Qwen4ExpExperimentalForCausalLM"
_EXP = "vllm_torchtpu.models.qwen4_exp.experimental"


def test_register_adds_only_the_tiers_names():
    with (
        mock.patch.object(ModelRegistry, "register_model") as register_model,
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        mock.patch.object(patch_registry, "PATCHES", patch_registry.PATCHES),
    ):
        # The tier is a listed model directory: plugin load, or an earlier
        # test that runs register_model_directories(), may have added its
        # adapter already. patch.dict puts it back on exit.
        model_adapters._FACTORIES.pop(_ARCH, None)
        hooks_before = dict(MODELS_CONFIG_MAP)
        adapters_before = set(model_adapters._FACTORIES)
        pkg.register()
        changed = {
            arch
            for arch, hook in MODELS_CONFIG_MAP.items()
            if hooks_before.get(arch) is not hook
        }
        hook = MODELS_CONFIG_MAP[_ARCH]
        new_adapters = set(model_adapters._FACTORIES) - adapters_before
        factory = model_adapters._FACTORIES[_ARCH]
        setup = model_adapters._SETUPS[_ARCH]
    registered = {call.args[0]: call.args[1] for call in register_model.call_args_list}
    assert registered == {
        _ARCH: f"{_EXP}.model:Qwen4ExpForCausalLM",
        "Qwen4ExpExperimentalMTP": f"{_EXP}.mtp:Qwen4ExpMTP",
    }
    assert changed == new_adapters == {_ARCH}
    assert hook.__name__ == "TPUQwen4ExpExperimentalConfigHook"
    assert factory is pkg._make_adapter
    assert setup is pkg._setup_runner


def test_register_and_shared_features_are_import_free():
    # The model directory contract check, before a PR lists the tier.
    res = _check_import_free("qwen4_exp.experimental")
    assert res.returncode == 0, res.stderr[-3000:]


def _config(arch: str, additional, speculative=None) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch),
        additional_config=additional,
        speculative_config=speculative,
    )


_WITH_PLAN = {plan.PLAN_KEY: {"profile": DEFAULT_PROFILE}}
_NO_PLAN = [None, {}, {"other": 1}, {plan.PLAN_KEY: None}]
_NO_PLAN_IDS = ["no-additional-config", "empty", "no-model-plan", "model-plan-none"]


def test_plan_key_is_the_plans():
    assert pkg._PLAN_KEY == plan.PLAN_KEY


@pytest.mark.parametrize(
    ("additional", "served"),
    [*((a, False) for a in _NO_PLAN), (_WITH_PLAN, True)],
    ids=[*_NO_PLAN_IDS, "model-plan"],
)
def test_serves_only_the_tiers_architecture_with_a_model_plan(additional, served):
    assert pkg.serves(_config(_ARCH, additional)) is served
    for arch in (*_CORE_ARCHS, "OtherModel"):
        assert pkg.serves(_config(arch, additional)) is False


@pytest.fixture
def _registries():
    with (
        mock.patch.dict(ModelRegistry.models),
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        mock.patch.object(patch_registry, "PATCHES", patch_registry.PATCHES),
        # A VllmConfig the tier serves runs platform_activation, whose BlockTable
        # patch would stay on the class for later tests; False also keeps it
        # out of patch_registry._applied.
        mock.patch(f"{_EXP}.patch.maybe_patch_block_table_version", return_value=False),
    ):
        register_models()
        pkg.register()
        yield


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("arch", _CORE_ARCHS)
def test_core_architectures_keep_cores_entries(arch):
    from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM

    assert ModelRegistry.models[arch].load_model_cls() is Qwen4ExpForCausalLM
    assert MODELS_CONFIG_MAP[arch] is TPUQwen4ExpConfig
    assert arch not in model_adapters._FACTORIES
    assert arch not in model_adapters._SETUPS


@pytest.mark.usefixtures("_registries")
def test_tier_architecture_serves_the_tiers_model():
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.mtp import Qwen4ExpMTP

    assert ModelRegistry.models[_ARCH].load_model_cls() is Qwen4ExpForCausalLM
    assert ModelRegistry.models[pkg.MTP_ARCHITECTURE].load_model_cls() is Qwen4ExpMTP
    assert ModelRegistry.models[pkg.CORE_MTP_ARCHITECTURE].load_model_cls() is not (
        Qwen4ExpMTP
    )
    # Block size, the unified pool and PCP read the GDN layout by name.
    assert _ARCH in POOLED_GDN_ARCHITECTURES


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize("additional", _NO_PLAN, ids=_NO_PLAN_IDS)
def test_tier_config_hook_needs_a_model_plan(additional):
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config") as exp,
        pytest.raises(ValueError, match="needs a model plan"),
    ):
        MODELS_CONFIG_MAP[_ARCH].verify_and_update_config(_config(_ARCH, additional))
    exp.assert_not_called()


@pytest.mark.usefixtures("_registries")
def test_tier_config_hook_runs_the_tiers_config():
    cfg = _config(_ARCH, _WITH_PLAN)
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config") as exp,
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.config.TPUQwen4ExpConfig."
            "verify_and_update_config"
        ) as core,
    ):
        MODELS_CONFIG_MAP[_ARCH].verify_and_update_config(cfg)
    exp.assert_called_once_with(cfg)
    core.assert_not_called()


@pytest.mark.usefixtures("_registries")
def test_tier_config_hook_retargets_the_mtp_draft():
    draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen4ExpMTP"]))
    spec = SimpleNamespace(
        method="mtp", draft_model_config=draft, update_arch_=mock.Mock()
    )
    cfg = _config(_ARCH, _WITH_PLAN, spec)
    with mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config"):
        MODELS_CONFIG_MAP[_ARCH].verify_and_update_config(cfg)
    assert draft.hf_config.architectures == ["Qwen4ExpExperimentalMTP"]
    spec.update_arch_.assert_called_once_with()


def test_retarget_leaves_other_drafts_alone():
    # A non-MTP method is rejected later by validate_mtp_config.
    for method, archs in (
        ("eagle3", ["SomeEagle3"]),
        ("mtp", ["Qwen4ExpExperimentalMTP"]),
    ):
        draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=list(archs)))
        spec = SimpleNamespace(
            method=method, draft_model_config=draft, update_arch_=mock.Mock()
        )
        pkg._retarget_mtp_draft(_config(_ARCH, _WITH_PLAN, spec))
        assert draft.hf_config.architectures == archs
        spec.update_arch_.assert_not_called()


@pytest.mark.usefixtures("_registries")
@pytest.mark.parametrize(
    "draft_archs",
    [["Eagle3LlamaForCausalLM"], ["Qwen4MoeForCausalLM"], None],
    ids=["separate-draft-model", "qwen4-moe-draft", "draft-is-target-config"],
)
def test_tier_config_hook_rejects_an_mtp_draft_that_is_not_the_tiers(draft_archs):
    """method='mtp' whose draft is not the checkpoint's Qwen4ExpMTP fails at
    startup instead of loading on the shared proposer."""
    cfg = _config(_ARCH, _WITH_PLAN)
    if draft_archs is None:
        cfg.model_config.hf_config = SimpleNamespace(architectures=[_ARCH])
        draft = cfg.model_config
    else:
        draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=draft_archs))
    cfg.speculative_config = SimpleNamespace(
        method="mtp", draft_model_config=draft, update_arch_=mock.Mock()
    )
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config"),
        pytest.raises(ValueError, match="needs the checkpoint's own Qwen4ExpMTP"),
    ):
        MODELS_CONFIG_MAP[_ARCH].verify_and_update_config(cfg)
    cfg.speculative_config.update_arch_.assert_not_called()


@pytest.mark.usefixtures("_registries")
def test_runner_hooks_only_for_the_tiers_architecture():
    for arch in _CORE_ARCHS:
        core = _config(arch, _WITH_PLAN)
        with mock.patch(f"{_EXP}.hooks.setup_runner") as setup:
            model_adapters.run_model_setup(core)
        setup.assert_not_called()
        runner = SimpleNamespace(vllm_config=core, model_config=core.model_config)
        assert model_adapters.select_model_adapter(runner) is None

    served = _config(_ARCH, _WITH_PLAN)
    with mock.patch(f"{_EXP}.hooks.setup_runner") as setup:
        model_adapters.run_model_setup(served)
    setup.assert_called_once_with(served)
    sentinel = model_adapters.ModelHooks()
    runner = SimpleNamespace(vllm_config=served, model_config=served.model_config)
    with mock.patch(f"{_EXP}.hooks.make_adapter", return_value=sentinel) as make:
        assert model_adapters.select_model_adapter(runner) is sentinel
    make.assert_called_once_with(runner)


# vLLM's real ModelConfig on a tiny Qwen4Exp checkpoint: --hf-overrides
# architectures selects the tier, and the loader's per-process model class
# cache keys on the architectures, so both resolve in one process.


@pytest.fixture
def checkpoint(tmp_path):
    Qwen4ExpConfig(
        text_config={
            "vocab_size": 512,
            "hidden_size": 64,
            "hc_count": 4,
            "hc_lowrank": 8,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "mtp_num_hidden_layers": 1,
            "ple_layer_ids": [2],
            "eos_token_id": 1,
        },
        architectures=["Qwen4ExpForConditionalGeneration"],
    ).save_pretrained(tmp_path)
    return str(tmp_path)


def _model_config(checkpoint, tier: bool) -> ModelConfig:
    return ModelConfig(
        model=checkpoint,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=2048,
        hf_overrides={"architectures": [_ARCH]} if tier else {},
    )


@pytest.mark.usefixtures("_registries")
def test_the_override_selects_the_tier(checkpoint):
    core, tier = _model_config(checkpoint, False), _model_config(checkpoint, True)
    assert core.architecture == "Qwen4ExpForConditionalGeneration"
    assert tier.architecture == _ARCH
    assert tier.hf_config.model_type == "qwen4_exp"
    with_plan = {plan.PLAN_KEY: {"profile": DEFAULT_PROFILE}}
    assert not pkg.serves(
        SimpleNamespace(model_config=core, additional_config=with_plan)
    )
    assert pkg.serves(SimpleNamespace(model_config=tier, additional_config=with_plan))


@pytest.mark.usefixtures("_registries")
def test_get_model_cls_gives_each_architecture_its_class_in_one_process(checkpoint):
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM as Tier,
    )
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM as Core

    with mock.patch.dict(loader_utils._MODEL_ARCH_BY_HASH, clear=True):
        for tier, want in ((False, Core), (True, Tier), (False, Core)):
            assert loader_utils.get_model_cls(_model_config(checkpoint, tier)) is want


@pytest.mark.usefixtures("_registries")
def test_the_tier_builds_its_vllm_config(checkpoint):
    """Prefix caching stays on, so the platform's GDN pool layout check runs
    for the tier. vLLM keys engram_config on the architecture name, so the
    tier's stays None, as for core's Qwen4-MoE names; no code in
    vllm_torchtpu reads it."""
    from vllm.config import DeviceConfig, VllmConfig

    with mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config"):
        config = VllmConfig(
            model_config=_model_config(checkpoint, True),
            device_config=DeviceConfig(device="cpu"),
            additional_config=_WITH_PLAN,
        )
    assert config.engram_config is None


@pytest.mark.parametrize("arch", _CORE_ARCHS)
def test_register_layers_keeps_cores_entries(arch):
    # Plugin load runs register_models() then the listed directories'
    # register(): core's entries stay, the tier's are added beside them.
    from vllm_torchtpu.layers import register_layers
    from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM as Tier,
    )
    from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM as Core

    with (
        mock.patch.dict(ModelRegistry.models),
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        # register_layers() runs the tier's register(), which adds its patch.
        mock.patch.object(patch_registry, "PATCHES", patch_registry.PATCHES),
    ):
        register_layers()
        assert ModelRegistry.models[arch].load_model_cls() is Core
        assert MODELS_CONFIG_MAP[arch] is TPUQwen4ExpConfig
        assert ModelRegistry.models[_ARCH].load_model_cls() is Tier
        assert MODELS_CONFIG_MAP[_ARCH].__name__ == (
            "TPUQwen4ExpExperimentalConfigHook"
        )


@pytest.mark.usefixtures("_registries")
def test_vllm_config_retargets_the_tiers_mtp_draft(checkpoint):
    """vLLM's real SpeculativeConfig names core's draft for any qwen4_exp
    target; the tier's config hook, run by VllmConfig, renames it to the
    tier's draft, which the folder proposer is keyed on."""
    from vllm.config import DeviceConfig, ParallelConfig, SpeculativeConfig, VllmConfig

    from vllm_torchtpu.models.qwen4_exp.experimental import hooks
    from vllm_torchtpu.models.qwen4_exp.experimental.mtp import Qwen4ExpMTP
    from vllm_torchtpu.spec_decode import proposer_registry

    target = _model_config(checkpoint, True)
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    assert spec.draft_model_config.architecture == pkg.CORE_MTP_ARCHITECTURE
    with (
        mock.patch(f"{_EXP}.config.TPUQwen4ExpConfig.verify_and_update_config"),
        mock.patch.dict(proposer_registry._FACTORIES, clear=True),
    ):
        cfg = VllmConfig(
            model_config=target,
            device_config=DeviceConfig(device="cpu"),
            speculative_config=spec,
            additional_config=_WITH_PLAN,
        )
        proposer_registry.register_draft_proposer(
            hooks.MTP_DRAFT_ARCHITECTURES, hooks.make_draft_proposer
        )
        selected = proposer_registry.select_draft_proposer(cfg)
    draft = cfg.speculative_config.draft_model_config
    assert draft.architecture == pkg.MTP_ARCHITECTURE
    assert ModelRegistry.resolve_model_cls(draft.architectures, draft)[0] is (
        Qwen4ExpMTP
    )
    assert cfg.model_config.architecture == _ARCH
    assert selected is hooks.make_draft_proposer


def test_shared_features_is_empty_for_other_models():
    with mock.patch(f"{_EXP}.plan.shared_features") as plan_features:
        for arch in ("OtherModel", *_CORE_ARCHS):
            assert pkg.shared_features(_config(arch, {})) == {}
    plan_features.assert_not_called()


@pytest.fixture
def _fresh_features():
    model_features.reset()
    yield
    model_features.reset()


@pytest.mark.parametrize(
    "arch", [*_CORE_ARCHS, "Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration"]
)
def test_a_model_plan_on_cores_architecture_fails(arch):
    # Core would serve the checkpoint and ignore the plan.
    with (
        mock.patch(f"{_EXP}.plan.shared_features") as plan_features,
        pytest.raises(ValueError, match="ignores model_plan"),
    ):
        pkg.shared_features(_config(arch, _WITH_PLAN))
    plan_features.assert_not_called()
    for additional in _NO_PLAN:
        assert pkg.shared_features(_config(arch, additional)) == {}


@pytest.mark.usefixtures("_fresh_features")
def test_configure_fails_for_a_model_plan_on_cores_architecture(monkeypatch):
    # The listed tier's shared_features() runs in model_features.configure()
    # for every config, core's included.
    monkeypatch.setattr(models, "MODEL_DIRECTORIES", ("qwen4_exp.experimental",))
    with pytest.raises(ValueError, match="ignores model_plan"):
        model_features.configure(_config(_CORE_ARCHS[0], _WITH_PLAN))


def test_shared_features_asks_the_plan_for_the_tier():
    cfg = _config(_ARCH, _WITH_PLAN)
    with mock.patch(
        f"{_EXP}.plan.shared_features", return_value={"asked": True}
    ) as plan_features:
        assert pkg.shared_features(cfg) == {"asked": True}
    plan_features.assert_called_once_with(cfg)


@pytest.mark.parametrize("additional", _NO_PLAN, ids=_NO_PLAN_IDS)
def test_shared_features_are_empty_without_a_model_plan(additional):
    with mock.patch(f"{_EXP}.plan.shared_features") as plan_features:
        assert pkg.shared_features(_config(_ARCH, additional)) == {}
    plan_features.assert_not_called()


def _served_config(profile: str) -> SimpleNamespace:
    return _config(_ARCH, {plan.PLAN_KEY: {"profile": profile}})


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_shared_features_are_shared_features_fields(profile):
    # model_features.configure() raises on a name SharedFeatures does not
    # define; every profile asks only for fields shared code has.
    fields = {field.name for field in dataclasses.fields(model_features.SharedFeatures)}
    asked = pkg.shared_features(_served_config(profile))
    assert set(asked) <= fields, sorted(set(asked) - fields)


@pytest.mark.usefixtures("_fresh_features")
def test_configure_collects_the_tier_shared_features(monkeypatch):
    # configure() over the listed tier, as at plugin load.
    monkeypatch.setattr(models, "MODEL_DIRECTORIES", ("qwen4_exp.experimental",))
    cfg = _served_config(DEFAULT_PROFILE)
    model_features.configure(cfg)
    assert model_features.current() == model_features.SharedFeatures(
        **pkg.shared_features(cfg)
    )
