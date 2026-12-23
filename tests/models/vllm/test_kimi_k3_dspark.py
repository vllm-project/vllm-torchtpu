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
"""The Kimi-K3 DSpark draft keeps its own model under ``method="dspark"``."""

from types import SimpleNamespace

from vllm.model_executor.models.registry import _ModelInfo
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

from vllm_torchtpu.models.vllm.kimi_k3 import K3DSparkForCausalLM


def test_k3_dspark_draft_keeps_its_architecture():
    """vLLM's DSpark config takes a draft whose model declares no speculator
    config class for DeepSeek-V4's in-target draft and rewrites it to
    DSparkDraftModel, which cannot build from the K3 draft's config."""
    # What the registry reports for the class, as ModelConfig reads it.
    # test_kimi_architectures_are_registered checks that K3DSparkModel maps
    # to this class.
    info = _ModelInfo.from_model_cls(K3DSparkForCausalLM)
    assert info.speculator_config_class == (
        f"{DSparkSpeculatorConfig.__module__}.{DSparkSpeculatorConfig.__qualname__}"
    )

    hf_config = SimpleNamespace(model_type="k3_dspark", architectures=["K3DSparkModel"])
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            speculator_config_class=info.speculator_config_class,
            hf_config=hf_config,
            architectures=hf_config.architectures,
        ),
        target_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="kimi_k3")
        ),
        kv_cache_dtype="fp8",
    )
    DSparkSpeculatorConfig.adapt_draft_model_config(spec)
    assert hf_config.architectures == ["K3DSparkModel"]
    assert hf_config.model_type == "k3_dspark"


def test_k3_dspark_is_unused_checkpoint_weight():
    """The loader skips borrowed head/embed and unused confidence-head tensors."""
    draft = object.__new__(K3DSparkForCausalLM)
    for unused_name in (
        "embed_tokens.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "confidence_head.proj.weight",
    ):
        assert draft.is_unused_checkpoint_weight(unused_name) is True
    for used_name in (
        "layers.0.self_attn.q_a_proj.weight",
        "markov_head.markov_w1.weight",
        "final_norm.weight",
    ):
        assert draft.is_unused_checkpoint_weight(used_name) is False
