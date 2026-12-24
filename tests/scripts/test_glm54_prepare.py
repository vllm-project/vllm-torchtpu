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
"""Offline configuration checks for the GLM Loop dummy benchmark."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/glm54_bench/prepare.py"


def test_prepare_dummy_config(tmp_path: Path) -> None:
    output = tmp_path / "model"
    subprocess.run([sys.executable, _SCRIPT, "--output", output], check=True)
    config = json.loads((output / "config.json").read_text())
    mapping = json.loads((output / "layer_map.json").read_text())
    assert config["model_type"] == "glm_loop_text"
    assert config["architectures"] == ["GlmLoopForCausalLM"]
    assert config["num_hidden_layers"] == mapping["mtp_physical"] == 12
    assert config["num_nextn_predict_layers"] == 1
    assert mapping["mtp_original"] == 78
    original = mapping["physical_to_original"]
    assert original == [*range(4), *range(26, 32), 54, 55]
    assert [original[i] for i in mapping["effective_to_physical"]] == [
        *range(4),
        *range(26, 32),
        *range(26, 32),
        54,
        55,
    ]
    assert config["mlp_layer_types"] == ["dense"] * 3 + ["sparse"] * 9
    assert config["indexer_types"] == [
        "full" if i in (0, 1, 2, 26, 30, 54) else "shared" for i in original
    ]
    quant = config["quantization_config"]
    assert quant["quant_method"] == "fp8"
    assert quant["weight_block_size"] == [128, 128]
    assert "model.layers.12.mlp.gate" in quant["ignored_layers"]


def test_reject_mixed_model_directory(tmp_path: Path) -> None:
    existing = tmp_path / "config.json"
    existing.write_text("existing")
    result = subprocess.run(
        [sys.executable, _SCRIPT, "--output", tmp_path], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "empty output directory" in result.stderr
    assert existing.read_text() == "existing"
    assert not (tmp_path / "layer_map.json").exists()


def test_route_a_expands_the_generated_config(tmp_path: Path) -> None:
    pytest.importorskip("vllm")
    from vllm_torchtpu.models.vllm.glm_loop.config import (
        GlmLoopTextConfig,
        _patched_hf_config_override,
        expand_glm_loop_config,
    )

    subprocess.run([sys.executable, _SCRIPT, "--output", tmp_path], check=True)
    mapping = json.loads((tmp_path / "layer_map.json").read_text())
    cfg = GlmLoopTextConfig.from_pretrained(tmp_path, local_files_only=True)
    layout = expand_glm_loop_config(cfg)
    assert list(layout.effective_to_physical) == mapping["effective_to_physical"]
    assert cfg.index_topk_pattern == "FFFSFSSSFSSSSSSSFS"
    assert (
        cfg.quantization_config["ignored_layers"].count("model.layers.16.mlp.gate") == 1
    )
    draft = _patched_hf_config_override(cfg)
    assert draft.num_hidden_layers == mapping["mtp_physical"]
    assert draft.architectures == ["GlmLoopMTPModel"]
    assert "mtp.model.layers.12.mlp.gate" in draft.quantization_config["ignored_layers"]


def test_prepare_full_model(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, _SCRIPT, "--full", "--output", tmp_path], check=True
    )
    config = json.loads((tmp_path / "config.json").read_text())
    mapping = json.loads((tmp_path / "layer_map.json").read_text())
    assert config["num_hidden_layers"] == mapping["mtp_physical"] == 78
    assert mapping["effective_to_physical"] == [*range(54), *range(26, 78)]
    assert config["indexer_types"][38:42] == ["full", "shared", "shared", "shared"]
    assert "model.layers.78.mlp.gate" in config["quantization_config"]["ignored_layers"]
