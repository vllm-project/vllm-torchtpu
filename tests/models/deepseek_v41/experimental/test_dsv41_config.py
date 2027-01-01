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
"""Serving policy validation and serialization contracts."""

import copy
import json
from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.config import (
    DeepseekV41Config,
    ExecutionMode,
    MoEBackend,
    verify_and_update_config,
)


def config(**policy):
    return SimpleNamespace(
        additional_config={"deepseek_v41": policy, "unrelated": 17},
        engram_config=SimpleNamespace(cpu_offload=True),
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
@pytest.mark.parametrize("moe", ["fused_ep_w4a8"])
def test_policy_round_trips_to_worker_and_config_hash_input(execution, moe):
    cfg = config(execution=execution, moe=moe)
    verify_and_update_config(cfg)
    before = json.dumps(cfg.additional_config, sort_keys=True)
    worker = copy.deepcopy(cfg)
    verify_and_update_config(worker)
    assert json.dumps(worker.additional_config, sort_keys=True) == before
    assert DeepseekV41Config.from_vllm_config(worker) == DeepseekV41Config.parse(
        dict(execution=execution, moe=moe)
    )
    assert worker.additional_config["unrelated"] == 17


@pytest.mark.parametrize(
    "policy",
    [
        {"moe": "adaptive"},
        {"tile": 48},
        {"execution": True},
        {"engram": "gpu"},
        {"engram_transfer": "copy"},
        {"engram_transfer": "raw_dma"},
    ],
)
def test_rejects_unknown_or_mistyped_options(policy):
    with pytest.raises((ValueError, TypeError)):
        verify_and_update_config(config(**policy))


def test_defaults_are_explicit_and_do_not_enable_approximation():
    assert DeepseekV41Config.parse({}) == DeepseekV41Config(
        execution=ExecutionMode.FULL, moe=MoEBackend.GMM
    )
    cfg = config()
    del cfg.additional_config["deepseek_v41"]
    assert DeepseekV41Config.from_vllm_config(cfg) == DeepseekV41Config()


@pytest.mark.parametrize("policy", [{}, {"moe": "gmm"}])
def test_only_the_fused_ep_backend_is_served(policy):
    with pytest.raises(NotImplementedError, match="fused_ep_w4a8"):
        verify_and_update_config(config(**policy))


def test_explicit_backend_requires_ep_and_fp4():
    cfg = config(moe="fused_ep_w4a8")
    cfg.parallel_config.enable_expert_parallel = False
    with pytest.raises(ValueError, match="expert-parallel"):
        verify_and_update_config(cfg)
    cfg.parallel_config.enable_expert_parallel = True
    cfg.model_config.hf_config.expert_dtype = "fp8"
    with pytest.raises(ValueError, match="FP4"):
        verify_and_update_config(cfg)


def test_ced_requires_bounded_prefix_replay():
    cfg = config(execution="ced", moe="fused_ep_w4a8")
    cfg.cache_config.swa_bounded_replay = False
    with pytest.raises(ValueError, match="swa-bounded-replay"):
        verify_and_update_config(cfg)


def test_execution_selection_changes_serialized_config():
    cfg = config(moe="fused_ep_w4a8")
    verify_and_update_config(cfg)
    baseline = json.dumps(cfg.additional_config, sort_keys=True)
    cfg.additional_config["deepseek_v41"]["execution"] = ExecutionMode.CED
    verify_and_update_config(cfg)
    assert json.dumps(cfg.additional_config, sort_keys=True) != baseline


@pytest.mark.parametrize("offload", [False, True])
def test_standard_engram_config_controls_placement(offload):
    from vllm_torchtpu.models.deepseek_v41.experimental.config import engram_cpu_offload

    cfg = config(moe="fused_ep_w4a8")
    cfg.engram_config.cpu_offload = offload
    verify_and_update_config(cfg)
    assert engram_cpu_offload(cfg) is offload


def test_expert_layout_is_not_served():
    with pytest.raises(ValueError, match="expert_layout"):
        verify_and_update_config(config(moe="fused_ep_w4a8", expert_layout="x"))
    with pytest.raises(TypeError):
        verify_and_update_config(config(moe="fused_ep_w4a8", expert_layout=3))


# None leaves the key out, so main's default for in-graph RoPE applies.
@pytest.mark.parametrize("requested", [True, None])
def test_in_graph_rope_is_turned_off(requested):
    from vllm_torchtpu import rope_in_graph_flag

    cfg = config(moe="fused_ep_w4a8")
    if requested is not None:
        cfg.additional_config[rope_in_graph_flag.KEY] = requested
    verify_and_update_config(cfg)
    assert rope_in_graph_flag.in_graph_enabled(cfg) is False
