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
"""CPU tests for the Ministral 3 config hook."""

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models import config as model_configs
from vllm.model_executor.models.mistral import MistralAttention

from vllm_torchtpu.models import ministral_3_3b_instruct_2512 as ministral3
from vllm_torchtpu.models.ministral_3_3b_instruct_2512.config import (
    TPUMinistral3Config,
)

pytestmark = pytest.mark.usefixtures("cpu_model_tests")

# text_config.rope_parameters of mistralai/Ministral-3-3B-Instruct-2512.
_ROPE_PARAMETERS = {
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "factor": 16.0,
    "llama_4_scaling_beta": 0.1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": 16384,
    "rope_theta": 1000000.0,
    "rope_type": "yarn",
    "type": "yarn",
}


def _vllm_config(text_config):
    return SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text_config))


def _attention_scale(text_config, positions):
    """MistralAttention's query scale, from the config as its __init__ reads it."""
    scaling = text_config.llama_4_scaling
    attn = SimpleNamespace(
        llama_4_scaling_beta=scaling["beta"],
        llama_4_scaling_original_max_position_embeddings=scaling[
            "original_max_position_embeddings"
        ],
    )
    return MistralAttention._get_llama_4_attn_scale(attn, positions).squeeze(-1)


def test_register_installs_the_hook(monkeypatch):
    monkeypatch.setattr(model_configs, "MODELS_CONFIG_MAP", {})

    ministral3.register()

    hook = model_configs.MODELS_CONFIG_MAP["Mistral3ForConditionalGeneration"]
    assert hook is TPUMinistral3Config


def test_hf_config_gets_llama_4_scaling():
    text_config = SimpleNamespace(rope_parameters=dict(_ROPE_PARAMETERS))

    TPUMinistral3Config.verify_and_update_config(_vllm_config(text_config))

    assert text_config.llama_4_scaling == {
        "original_max_position_embeddings": 16384,
        "beta": 0.1,
    }
    positions = torch.tensor([0, 16383, 16384, 32767, 32768, 100000])
    expected = [1 + 0.1 * math.log(1 + p // 16384) for p in positions.tolist()]
    torch.testing.assert_close(
        _attention_scale(text_config, positions),
        torch.tensor(expected),
    )


def test_mistral_format_scaling_is_kept():
    params_json = {"original_max_position_embeddings": 8192, "beta": 0.2}
    text_config = SimpleNamespace(
        rope_parameters=dict(_ROPE_PARAMETERS), llama_4_scaling=params_json
    )

    TPUMinistral3Config.verify_and_update_config(_vllm_config(text_config))

    assert text_config.llama_4_scaling is params_json


def test_config_without_llama_4_scaling_is_unchanged():
    # Pixtral and Mistral Small 3.x share the architecture without the scaling.
    rope = {k: v for k, v in _ROPE_PARAMETERS.items() if k != "llama_4_scaling_beta"}
    text_config = SimpleNamespace(rope_parameters=rope)

    TPUMinistral3Config.verify_and_update_config(_vllm_config(text_config))

    assert getattr(text_config, "llama_4_scaling", None) is None


def test_plans_equal_their_snapshots():
    model_dir = Path(ministral3.__file__).parent
    plans = ast.literal_eval(
        ast.parse((model_dir / "plans.py").read_text()).body[-1].value
    )
    snapshots = {
        p.stem: json.loads(p.read_text())
        for p in (model_dir / "validation" / "plan_snapshots").glob("*.json")
    }

    assert snapshots == {name: {"plan": name, **plan} for name, plan in plans.items()}
