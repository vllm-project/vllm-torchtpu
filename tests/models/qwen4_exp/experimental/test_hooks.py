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
"""Registration hook of experimental Qwen3.8-Flash."""

from unittest import mock

import pytest

import vllm_torchtpu.models.qwen4_exp.experimental as pkg
from vllm_torchtpu.models.qwen4_exp.experimental import hooks


def test_register_runtime_registers_runner_extensions():
    from vllm_torchtpu.compilation import tpu_compiler

    # The real register_compile_cache_key (it checks that each path exists)
    # on empty registries, restored afterwards.
    with (
        mock.patch.dict(tpu_compiler._MODEL_CACHE_KEY_PATHS, clear=True),
        mock.patch.dict(tpu_compiler._MODEL_ENV_FACTORS, clear=True),
        mock.patch.object(tpu_compiler, "_COMPILE_HASH_COMPUTED", False),
    ):
        hooks.register_runtime()
        paths = dict(tpu_compiler._MODEL_CACHE_KEY_PATHS)
        env_factors = dict(tpu_compiler._MODEL_ENV_FACTORS)
    assert set(paths) == set(env_factors) == {"qwen4_exp"}
    folder = "vllm_torchtpu/models/qwen4_exp/experimental/"
    assert paths["qwen4_exp"] == (
        folder + "pool_layout.py",
        folder + "moe_decode.py",
        folder + "sample/candidate_sampling.py",
    )
    # The registry calls env_factors(vllm_config).
    factors = env_factors["qwen4_exp"](None)
    assert {"model_plan", "model_plan_features"} <= set(factors)
    # The megakernel options are plan features, hashed with the rest.
    assert "VLLM_TPU_MK_DRAFT" in factors["model_plan_features"]


def test_setup_binds_the_plan_then_registers_the_runtime():
    order = []
    with (
        mock.patch.object(
            hooks.plan, "bind", side_effect=lambda cfg: order.append(("bind", cfg))
        ),
        mock.patch.object(
            hooks, "register_runtime", side_effect=lambda: order.append("runtime")
        ),
    ):
        hooks.setup_runner("cfg")
    assert order == [("bind", "cfg"), "runtime"]


def test_setup_runs_first_in_the_runner_init():
    """The stock runner runs the registered setup before anything else."""
    from vllm_torchtpu.runner import model_adapters
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    order = []

    def setup(cfg):
        order.append("setup")
        raise _Stop

    cfg = mock.MagicMock()
    cfg.model_config.architecture = pkg.ARCHITECTURES[0]
    with (
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        pytest.raises(_Stop),
    ):
        model_adapters.register_model_adapter(
            pkg.ARCHITECTURES, hooks.make_adapter, setup=setup
        )
        TPUModelRunner(cfg, None, profiler_rank=0, profiler_world_size=1)
    assert order == ["setup"]


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    ("arch", "additional", "installed"),
    [
        (pkg.ARCHITECTURES[0], {"model_plan": {"profile": "agentx-c32"}}, True),
        (pkg.ARCHITECTURES[0], {"model_plan": None}, False),
        ("Qwen4ExpForCausalLM", {"model_plan": {"profile": "agentx-c32"}}, False),
    ],
    ids=["tier-with-plan", "tier-no-plan", "core"],
)
def test_block_table_version_patch_only_for_a_served_config(
    arch, additional, installed
):
    from types import SimpleNamespace

    from vllm_torchtpu.models.qwen4_exp.experimental import patch

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch),
        additional_config=additional,
    )
    with mock.patch(
        "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
        "_install_block_table_version"
    ) as install:
        result = patch.maybe_patch_block_table_version(vllm_config=cfg)
        assert patch.maybe_patch_block_table_version(vllm_config=None) is False
    # False leaves the registry entry eligible for a later stage.
    assert result is (None if installed else False)
    assert install.call_count == int(installed)


_BLOCK_TABLE_PATCH = (
    "vllm_torchtpu.models.qwen4_exp.experimental.patch:maybe_patch_block_table_version"
)
_INSTALL = (
    "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
    "_install_block_table_version"
)


@pytest.fixture
def tier_patch_registry(monkeypatch):
    """`patch_registry` whose manifest is only the entry the tier's register()
    adds."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.runner import model_adapters

    monkeypatch.setattr(patch_registry, "PATCHES", ())
    monkeypatch.setattr(patch_registry, "_applied", set())
    with (
        mock.patch.object(ModelRegistry, "register_model"),
        mock.patch.dict(MODELS_CONFIG_MAP),
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
    ):
        pkg.register()
    assert [p.target for p in patch_registry.PATCHES] == [_BLOCK_TABLE_PATCH]
    return patch_registry


def test_patch_registry_installs_the_block_table_version_for_a_served_config(
    tier_patch_registry,
):
    # The worker's model_load stage: apply() passes vllm_config only to an
    # entry declared with vllm_config=True; without it the callback never
    # sees the served config and the version never counts.
    from types import SimpleNamespace

    served = SimpleNamespace(
        model_config=SimpleNamespace(architecture=pkg.ARCHITECTURES[0]),
        additional_config={"model_plan": {"profile": "agentx-c32"}},
    )
    with mock.patch(_INSTALL) as install:
        tier_patch_registry.apply(
            "model_load", model_config=served.model_config, vllm_config=served
        )
    install.assert_called_once_with()
    assert _BLOCK_TABLE_PATCH in tier_patch_registry._applied


def test_patch_registry_skips_a_config_without_a_model(tier_patch_registry):
    # TpuPlatform.check_and_update_config applies platform_activation for a
    # VllmConfig without a model too (CPU device: this host has no TPU).
    from vllm.config import DeviceConfig, VllmConfig

    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    assert cfg.model_config is None
    assert pkg.serves(cfg) is False
    with mock.patch(_INSTALL) as install:
        tier_patch_registry.apply(
            "platform_activation", model_config=cfg.model_config, vllm_config=cfg
        )
    install.assert_not_called()
    # Not consumed: a later stage with a served config still installs it.
    assert _BLOCK_TABLE_PATCH not in tier_patch_registry._applied
