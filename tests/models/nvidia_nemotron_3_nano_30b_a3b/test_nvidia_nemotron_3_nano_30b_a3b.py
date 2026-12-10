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
"""The Nemotron-3-Nano model directory: registration, model class and plans."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm_torchtpu.models import nvidia_nemotron_3_nano_30b_a3b as package
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b import plans

_DIR = Path(package.__file__).parent


def test_register_points_nemotron_h_at_the_directory_model(monkeypatch):
    from vllm.model_executor.models import ModelRegistry

    registered = {}
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda arch, path: registered.__setitem__(arch, path),
    )
    package.register()

    assert registered == {
        "NemotronHForCausalLM": (
            "vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model:"
            "NemotronHForCausalLM"
        )
    }


def test_model_declares_the_float32_conv_state_of_the_tpu_mixer():
    from vllm.model_executor.models import nemotron_h

    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model import (
        NemotronHForCausalLM,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            use_replayssm=False,
        ),
    )
    upstream = nemotron_h.NemotronHForCausalLM.get_mamba_state_dtype_from_config(
        vllm_config
    )
    ours = NemotronHForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    assert upstream[0] == torch.bfloat16
    assert ours == (torch.float32, *upstream[1:])


def test_every_plan_equals_its_snapshot():
    snapshots = {
        path.stem: json.loads(path.read_text())
        for path in (_DIR / "validation" / "plan_snapshots").glob("*.json")
    }

    assert set(snapshots) == set(plans.PLANS)
    for name, plan in plans.PLANS.items():
        assert snapshots[name] == {"plan": name, **plan}
