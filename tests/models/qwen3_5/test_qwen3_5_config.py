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
"""The Qwen3.5 MoE config hooks that vLLM runs while it builds `VllmConfig`."""

from types import SimpleNamespace

import pytest
import vllm.model_executor.models.config as models_config_mod
from vllm.config import VllmConfig

from vllm_torchtpu import rope_in_graph_flag
from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.models.qwen3_5 import register
from vllm_torchtpu.worker import cpu_pinning


def _vllm_config(architecture: str, additional_config: dict) -> SimpleNamespace:
    return SimpleNamespace(
        additional_config=additional_config,
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
        model_config=SimpleNamespace(
            architecture=architecture,
            config_updated=False,
            is_hybrid=False,
            convert_type="none",
            hf_text_config=SimpleNamespace(
                mamba_ssm_dtype="float32",
                rope_parameters={"mrope_section": [11, 11, 10]},
            ),
        ),
    )


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(
        models_config_mod,
        "MODELS_CONFIG_MAP",
        dict(models_config_mod.MODELS_CONFIG_MAP),
    )
    register()


@pytest.mark.usefixtures("registered")
@pytest.mark.parametrize(
    "architecture", ["Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"]
)
def test_hook_runs_upstream_hook_and_turns_on_the_host_options(architecture):
    vllm_config = _vllm_config(architecture, {})

    VllmConfig.try_verify_and_update_config(vllm_config)

    # Upstream's hook still ran.
    assert vllm_config.cache_config.mamba_ssm_cache_dtype == "float32"
    rope_parameters = vllm_config.model_config.hf_text_config.rope_parameters
    assert ("mrope_section" in rope_parameters) is (
        architecture == "Qwen3_5MoeForConditionalGeneration"
    )
    options = compile_options.get(vllm_config)
    assert options.fast_compiled_call is True
    assert options.lean_aot_forward is True
    assert options.direct_split_call is True
    assert cpu_pinning.enabled(vllm_config) is True
    assert rope_in_graph_flag.in_graph_enabled(vllm_config) is True


@pytest.mark.usefixtures("registered")
def test_hook_keeps_the_users_values():
    vllm_config = _vllm_config(
        "Qwen3_5MoeForConditionalGeneration",
        {
            compile_options.SECTION: {
                "fast_compiled_call": False,
                "lean_aot_forward": False,
                "direct_split_call": False,
            },
            cpu_pinning.KEY: False,
            rope_in_graph_flag.KEY: False,
        },
    )

    VllmConfig.try_verify_and_update_config(vllm_config)

    options = compile_options.get(vllm_config)
    assert options.fast_compiled_call is False
    assert options.lean_aot_forward is False
    assert options.direct_split_call is False
    assert cpu_pinning.enabled(vllm_config) is False
    assert rope_in_graph_flag.in_graph_enabled(vllm_config) is False


@pytest.mark.usefixtures("registered")
def test_hook_leaves_a_malformed_section_for_compile_options_to_reject():
    vllm_config = _vllm_config(
        "Qwen3_5MoeForConditionalGeneration", {compile_options.SECTION: True}
    )

    VllmConfig.try_verify_and_update_config(vllm_config)

    with pytest.raises(ValueError, match="must be a JSON object"):
        compile_options.get(vllm_config)
