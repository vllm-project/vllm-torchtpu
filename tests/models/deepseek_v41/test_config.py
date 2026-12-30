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
"""DeepSeek-V4.1 serving policy: parsing, checks and the published form."""

import copy
import json
from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.deepseek_v41 import config as dsv41_config
from vllm_torchtpu.models.deepseek_v41.config import (
    DeepseekV41Config,
    ExecutionMode,
    MoEBackend,
    TPUDeepseekV41Config,
    verify_policy,
)

_FUSED_EP_ENV = (
    "USE_MOE_FUSED_EP_KERNEL",
    "MOE_FUSED_EP_KERNEL_IMPL",
    "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE",
    "MOE_REQUANTIZE_BLOCK_SIZE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in _FUSED_EP_ENV:
        monkeypatch.delenv(name, raising=False)


def config(**policy):
    return SimpleNamespace(
        additional_config={"deepseek_v41": policy, "unrelated": 17},
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True, prefill_context_parallel_size=1
        ),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(expert_dtype="fp4")),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, swa_bounded_replay=True
        ),
    )


@pytest.mark.parametrize("execution", ["full", "ced"])
@pytest.mark.parametrize("moe", ["gmm", "fused_ep_w4a8"])
def test_policy_round_trips_to_worker_and_config_hash_input(execution, moe):
    cfg = config(execution=execution, moe=moe)
    verify_policy(cfg)
    before = json.dumps(cfg.additional_config, sort_keys=True)
    worker = copy.deepcopy(cfg)
    verify_policy(worker)
    assert json.dumps(worker.additional_config, sort_keys=True) == before
    assert DeepseekV41Config.from_vllm_config(worker) == DeepseekV41Config(
        execution=ExecutionMode(execution), moe=MoEBackend(moe)
    )
    assert worker.additional_config["unrelated"] == 17


@pytest.mark.parametrize(
    "policy",
    [
        {"moe": "adaptive"},
        {"tile": 48},
        {"execution": True},
        {"engram": "gpu"},
        {"expert_layout": "dsv41_flash_dp8_c384_perm"},
    ],
)
def test_rejects_unknown_or_mistyped_options(policy):
    with pytest.raises((ValueError, TypeError)):
        verify_policy(config(**policy))


def test_rejects_a_policy_that_is_not_an_object():
    cfg = config()
    cfg.additional_config["deepseek_v41"] = "ced"
    with pytest.raises(TypeError):
        verify_policy(cfg)
    cfg.additional_config = None
    with pytest.raises(TypeError):
        verify_policy(cfg)


@pytest.mark.parametrize("missing", [True, False])
def test_defaults_are_explicit_and_do_not_enable_approximation(missing):
    cfg = config()
    if missing:
        del cfg.additional_config["deepseek_v41"]
    verify_policy(cfg)
    assert cfg.additional_config["deepseek_v41"] == {
        "execution": "full",
        "moe": "gmm",
    }


@pytest.mark.parametrize(
    "name,value",
    [
        ("MOE_FUSED_EP_KERNEL_IMPL", "adaptive"),
        ("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", "2"),
        ("MOE_REQUANTIZE_BLOCK_SIZE", "256"),
    ],
)
def test_fused_ep_cannot_be_reconfigured_by_environment(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="remove"):
        verify_policy(config(moe="fused_ep_w4a8"))


@pytest.mark.parametrize(
    "name,value",
    [("MOE_FUSED_EP_KERNEL_IMPL", "v2"), ("MOE_REQUANTIZE_BLOCK_SIZE", "512")],
)
def test_fused_ep_accepts_the_settings_it_runs_with(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    verify_policy(config(moe="fused_ep_w4a8"))


@pytest.mark.parametrize(
    "name,value",
    [("USE_MOE_FUSED_EP_KERNEL", "1"), ("MOE_FUSED_EP_KERNEL_IMPL", "v2")],
)
def test_gmm_refuses_an_environment_that_turns_fused_ep_on(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="moe=gmm"):
        verify_policy(config(moe="gmm"))


def test_gmm_ignores_the_fused_ep_requirements(monkeypatch):
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    monkeypatch.setenv("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", "2")
    cfg = config(moe="gmm")
    cfg.parallel_config.enable_expert_parallel = False
    cfg.model_config.hf_config.expert_dtype = "fp8"
    verify_policy(cfg)
    assert cfg.additional_config["deepseek_v41"]["moe"] == "gmm"


def test_fused_ep_requires_ep_and_fp4():
    cfg = config(moe="fused_ep_w4a8")
    cfg.parallel_config.enable_expert_parallel = False
    with pytest.raises(ValueError, match="expert-parallel"):
        verify_policy(cfg)
    cfg.parallel_config.enable_expert_parallel = True
    cfg.model_config.hf_config.expert_dtype = "fp8"
    with pytest.raises(ValueError, match="FP4"):
        verify_policy(cfg)
    del cfg.model_config.hf_config.expert_dtype
    verify_policy(cfg)


def test_moe_backend_flag_is_left_to_the_policy():
    cfg = config()
    cfg.kernel_config.moe_backend = "triton"
    with pytest.raises(ValueError, match="moe-backend"):
        verify_policy(cfg)


def test_ced_requires_bounded_prefix_replay_and_no_prefill_context_parallel():
    cfg = config(execution="ced")
    cfg.cache_config.swa_bounded_replay = False
    with pytest.raises(ValueError, match="swa-bounded-replay"):
        verify_policy(cfg)
    cfg.cache_config.enable_prefix_caching = False
    verify_policy(cfg)
    cfg.parallel_config.prefill_context_parallel_size = 2
    with pytest.raises(ValueError, match="prefill-context-parallel"):
        verify_policy(cfg)


def test_backend_selection_changes_serialized_config():
    cfg = config(moe="gmm")
    verify_policy(cfg)
    baseline = json.dumps(cfg.additional_config, sort_keys=True)
    cfg.additional_config["deepseek_v41"]["moe"] = MoEBackend.FUSED_EP_W4A8
    verify_policy(cfg)
    assert json.dumps(cfg.additional_config, sort_keys=True) != baseline


def test_hook_runs_vllms_deepseek_v4_checks_before_the_policy(monkeypatch):
    calls = []
    monkeypatch.setattr(
        dsv41_config.DeepseekV4ForCausalLMConfig,
        "verify_and_update_config",
        staticmethod(lambda vllm_config: calls.append("upstream")),
    )
    monkeypatch.setattr(
        dsv41_config, "verify_policy", lambda vllm_config: calls.append("policy")
    )
    TPUDeepseekV41Config.verify_and_update_config(config())
    assert calls == ["upstream", "policy"]


def test_hook_keeps_vllms_fp8_quantization_method_rewrite():
    hf_config = SimpleNamespace(
        model_type="deepseek_v41", quantization_config={"quant_method": "fp8"}
    )
    model_config = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)
    TPUDeepseekV41Config.verify_and_update_model_config(model_config)
    assert hf_config.quantization_config["quant_method"] == "deepseek_v4_fp8"
