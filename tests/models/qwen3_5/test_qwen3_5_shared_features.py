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

"""models/qwen3_5's shared_features(): the GDN kernel copy runs only for the
Qwen3.5 MoE architectures, at the hidden size and GDN geometry of a checkpoint
it was validated on (Qwen3.5-397B-A17B, Qwen3.5-35B-A3B), at a tensor-parallel
size that ran. Every configuration that matches no entry keeps kernels/gdn/v3,
including Qwen3.5-122B-A10B, which shares Qwen3.5-397B-A17B's GDN geometry,
and Qwen3.8-2.4T, which also loads as a Qwen3.5 MoE architecture."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_torchtpu import model_features, models
from vllm_torchtpu.kernels.gdn.v3 import wrapper as main_gdn_wrapper
from vllm_torchtpu.layers.core import gdn_attention
from vllm_torchtpu.models import qwen3_5
from vllm_torchtpu.models.qwen3_5.kernels.gdn import wrapper as qwen3_5_gdn_wrapper

_HF_CONFIGS = (
    Path(__file__).resolve().parents[2]
    / "megakernel"
    / "data"
    / "advisor"
    / "hf_configs"
)
COPY = {"gdn_kernel_module": qwen3_5.GDN_KERNEL_COPY}
MOE_ARCHITECTURES = ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")


def _text_config(name: str) -> SimpleNamespace:
    """The text config of a checkpoint's config.json kept under tests/."""
    config = json.loads((_HF_CONFIGS / f"{name}.json").read_text())["config"]
    return SimpleNamespace(**config.get("text_config", config))


# Qwen3.5-35B-A3B's and Qwen3.5-122B-A10B's text configs have no copy under
# tests/; their hidden size and GDN fields, from their config.json.
QWEN3_5_35B = SimpleNamespace(
    hidden_size=2048,
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
)
# Qwen3.5-397B-A17B's GDN geometry with a hidden size of 3072.
QWEN3_5_122B = SimpleNamespace(
    hidden_size=3072,
    linear_num_key_heads=16,
    linear_num_value_heads=64,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
)
QWEN3_5_397B = _text_config("qwen3.5-397b")
# Qwen3.8-2.4T loads as Qwen3_5MoeForCausalLM, with 128 GDN value heads.
QWEN3_8_2_4T = _text_config("qwen3.8-2.4t")


def _config(architecture: str, text_config, tp: int) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[architecture],
            architecture=architecture,
            hf_text_config=text_config,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        additional_config={},
    )


@pytest.mark.parametrize("architecture", MOE_ARCHITECTURES)
@pytest.mark.parametrize(
    ("text_config", "tp"),
    [(QWEN3_5_397B, 1), (QWEN3_5_397B, 2), (QWEN3_5_397B, 8), (QWEN3_5_35B, 4)],
    ids=["397b-tp1", "397b-tp2", "397b-tp8", "35b-tp4"],
)
def test_the_validated_configurations_run_the_copy(architecture, text_config, tp):
    assert qwen3_5.shared_features(_config(architecture, text_config, tp)) == COPY


@pytest.mark.parametrize("architecture", MOE_ARCHITECTURES)
@pytest.mark.parametrize(
    ("text_config", "tp"),
    [
        (QWEN3_5_397B, 4),
        (QWEN3_5_397B, 16),
        (QWEN3_5_35B, 1),
        (QWEN3_5_35B, 2),
        (QWEN3_5_35B, 8),
        *[(QWEN3_8_2_4T, tp) for tp in (1, 2, 4, 8, 16)],
        *[(QWEN3_5_122B, tp) for tp in (1, 2, 4, 8, 16)],
        (SimpleNamespace(), 8),
    ],
    ids=[
        "397b-tp4",
        "397b-tp16",
        "35b-tp1",
        "35b-tp2",
        "35b-tp8",
        *[f"qwen3.8-2.4t-tp{tp}" for tp in (1, 2, 4, 8, 16)],
        *[f"122b-tp{tp}" for tp in (1, 2, 4, 8, 16)],
        "no-gdn-fields",
    ],
)
def test_other_geometries_and_tp_sizes_keep_the_shared_kernel(
    architecture, text_config, tp
):
    assert qwen3_5.shared_features(_config(architecture, text_config, tp)) == {}


def test_qwen3_5_122b_shares_397b_gdn_geometry_but_keeps_the_shared_kernel():
    """The GDN geometry alone would admit Qwen3.5-122B-A10B at Qwen3.5-397B-A17B's
    TP sizes; its hidden size keeps it on kernels/gdn/v3."""
    gdn = [name for name in vars(QWEN3_5_122B) if name != "hidden_size"]
    assert [getattr(QWEN3_5_122B, n) for n in gdn] == [
        getattr(QWEN3_5_397B, n) for n in gdn
    ]
    assert QWEN3_5_122B.hidden_size != QWEN3_5_397B.hidden_size
    for architecture in MOE_ARCHITECTURES:
        for tp in (1, 2, 8):
            config = _config(architecture, QWEN3_5_122B, tp)
            assert qwen3_5.shared_features(config) == {}


@pytest.mark.parametrize(
    "architecture",
    [
        # Share the GDN pool layout and kernels/gdn/v3, not the copy.
        "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "KimiK3ForConditionalGeneration",
        "LlamaForCausalLM",
    ],
)
def test_other_architectures_keep_the_shared_kernel(architecture):
    for text_config, tp in ((QWEN3_5_397B, 8), (QWEN3_5_35B, 4)):
        assert qwen3_5.shared_features(_config(architecture, text_config, tp)) == {}


@pytest.mark.parametrize(
    "text_config", [QWEN3_5_397B, QWEN3_5_122B], ids=["397b", "122b"]
)
@pytest.mark.parametrize("missing", ["parallel_config", "hf_text_config"])
def test_a_config_without_a_parallel_or_text_config_raises(missing, text_config):
    """Every VllmConfig has a parallel config and every ModelConfig a text
    config. Without one, the gate raises, whether or not the geometry has an
    entry, instead of keeping kernels/gdn/v3 unnoticed."""
    config = _config(MOE_ARCHITECTURES[0], text_config, 8)
    holder = config if missing == "parallel_config" else config.model_config
    delattr(holder, missing)
    with pytest.raises(AttributeError, match=missing):
        qwen3_5.shared_features(config)


def test_the_folder_is_a_listed_model_directory():
    assert "qwen3_5" in models.MODEL_DIRECTORIES


@pytest.mark.parametrize(
    ("text_config", "tp", "expected"),
    [
        (QWEN3_5_397B, 8, qwen3_5_gdn_wrapper),
        (QWEN3_5_397B, 4, main_gdn_wrapper),
        (QWEN3_8_2_4T, 8, main_gdn_wrapper),
        (QWEN3_5_122B, 8, main_gdn_wrapper),
    ],
    ids=["397b-tp8", "397b-tp4", "qwen3.8-2.4t-tp8", "122b-tp8"],
)
def test_the_process_feature_selects_the_kernel(text_config, tp, expected):
    """Through the real `model_features.configure` and the listed model
    directories, into `gdn_kernel_wrapper` (the conftest fixture resets the
    features after the test)."""
    model_features.reset()
    model_features.configure(_config(MOE_ARCHITECTURES[1], text_config, tp))
    module = model_features.current().gdn_kernel_module
    assert gdn_attention.gdn_kernel_wrapper(module) is expected
