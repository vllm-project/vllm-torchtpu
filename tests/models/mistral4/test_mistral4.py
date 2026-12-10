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
"""Mistral-Small-4-119B-2603 is served from its native files by vLLM's
MistralLarge3ForCausalLM: the config mapping of the released params.json, the
registered classes, the native tensor names (FP8 scales included) and the
TP8 + EP8 plan, on CPU."""

import copy
import json
import math
from pathlib import Path

import pytest
from vllm.model_executor.models import ModelRegistry, mistral_large_3, pixtral
from vllm.transformers_utils.configs.mistral import adapt_config_dict

from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.mistral4 import plans as plans_module
from vllm_torchtpu.models.mistral4.model import (
    MistralLarge3ForCausalLM,
    PixtralForConditionalGeneration,
)
from vllm_torchtpu.models.mistral4.plans import PLANS
from vllm_torchtpu.models.vllm import register_models

# params.json of mistralai/Mistral-Small-4-119B-2603 (revision 7ecb947b), text
# fields plus the vision encoder entry that selects the Pixtral wrapper.
RELEASED_PARAMS = {
    "dim": 4096, "n_layers": 36, "head_dim": 128, "hidden_dim": 12288,
    "n_heads": 32, "n_kv_heads": 32, "rope_theta": 10000.0, "norm_eps": 1e-06,
    "vocab_size": 131072, "tied_embeddings": False,
    "max_position_embeddings": 1048576,
    "llama_4_scaling": {"original_max_position_embeddings": 8192, "beta": 0.1},
    "q_lora_rank": 1024, "qk_rope_head_dim": 64, "qk_nope_head_dim": 64,
    "kv_lora_rank": 256, "v_head_dim": 128,
    "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_act": "TENSOR"},
    "yarn": {"original_max_position_embeddings": 8192, "factor": 128,
             "apply_scale": False, "beta": 32, "alpha": 1},
    "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
            "first_k_dense_replace": 0, "num_experts": 128, "num_experts_per_tok": 4,
            "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
            "routed_scale": 1.0, "expert_hidden_dim": 2048, "num_shared_experts": 1},
    "vision_encoder": {
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        "intermediate_size": 4096, "num_hidden_layers": 24, "num_attention_heads": 16,
        "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 1024,
        "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14,
        "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False,
    },
}  # fmt: skip
FP8_LINEARS = (
    "attention.wq_a", "attention.wq_b", "attention.wkv_a_with_mqa",
    "attention.wkv_b", "attention.wo",
    "shared_experts.w1", "shared_experts.w2", "shared_experts.w3",
)  # fmt: skip
FP8_SUFFIXES = ("weight", "qscale_weight", "qscale_act")


@pytest.fixture(scope="module")
def config():
    return adapt_config_dict(copy.deepcopy(RELEASED_PARAMS), defaults={})


def test_architectures_resolve_to_vllm_classes():
    """No vllm-torchtpu registration replaces vLLM's classes for this checkpoint."""
    register_models()  # plugin load order
    register_model_directories()
    for arch, cls in (
        ("PixtralForConditionalGeneration", PixtralForConditionalGeneration),
        ("MistralLarge3ForCausalLM", MistralLarge3ForCausalLM),
    ):
        assert ModelRegistry.models[arch].load_model_cls() is cls
    assert PixtralForConditionalGeneration is pixtral.PixtralForConditionalGeneration
    assert MistralLarge3ForCausalLM is mistral_large_3.MistralLarge3ForCausalLM


def test_released_params_map_to_mistral_large_3(config):
    assert config.architectures == ["PixtralForConditionalGeneration"]
    text = config.text_config
    assert text.architectures == ["MistralLarge3ForCausalLM"]
    assert text.model_type == "deepseek_v3"
    expected = dict(
        hidden_size=4096, num_hidden_layers=36, num_attention_heads=32,
        q_lora_rank=1024, kv_lora_rank=256, qk_nope_head_dim=64,
        qk_rope_head_dim=64, v_head_dim=128, n_routed_experts=128,
        num_experts_per_tok=4, n_shared_experts=1, moe_intermediate_size=2048,
        first_k_dense_replace=0, n_group=1, topk_group=1,
        routed_scaling_factor=1.0, vocab_size=131072, tie_word_embeddings=False,
    )  # fmt: skip
    assert {k: getattr(text, k) for k in expected} == expected
    assert text.llama_4_scaling == RELEASED_PARAMS["llama_4_scaling"]
    assert config.quantization_config == {"quant_method": "fp8",
                                          "activation_scheme": "static"}  # fmt: skip


def test_released_yarn_parameters(config):
    """YaRN over 8192 with factor 128 and no cos/sin scaling (`apply_scale:
    false`); DeepseekV2 attention then scales the softmax by mscale**2."""
    rope = config.text_config.rope_parameters
    assert rope["rope_type"] == "yarn"
    assert rope["factor"] == 128.0 and rope["rope_theta"] == 10000.0
    assert rope["original_max_position_embeddings"] == 8192
    assert (rope["beta_fast"], rope["beta_slow"]) == (32.0, 1.0)
    assert rope["attention_factor"] == 1.0
    assert rope["mscale_all_dim"] == 1
    softmax_mscale = 0.1 * rope["mscale_all_dim"] * math.log(rope["factor"]) + 1.0
    assert softmax_mscale**2 == pytest.approx(2.2058, abs=1e-4)


def _native_text_names(layer: int, experts: int) -> list[str]:
    """Text tensors of one layer of the released consolidated checkpoint, as
    consolidated.safetensors.index.json lists them."""
    prefix = f"layers.{layer}."
    names = [
        f"{prefix}{n}.weight"
        for n in ("attention_norm", "ffn_norm", "attention.q_a_norm",
                  "attention.kv_a_norm", "gate")
    ]  # fmt: skip
    linears = list(FP8_LINEARS) + [
        f"experts.{e}.w{i}" for e in range(experts) for i in (1, 2, 3)
    ]
    names += [f"{prefix}{lin}.{s}" for lin in linears for s in FP8_SUFFIXES]
    return names


def test_native_names_map_to_vllm_parameters():
    """Every native text tensor, FP8 scales included, maps to the DeepseekV3
    parameter names vLLM's fp8 methods register (`weight_scale`, `input_scale`)."""
    mapper = MistralLarge3ForCausalLM.hf_to_vllm_mapper
    names = _native_text_names(layer=5, experts=2)
    names += ["tok_embeddings.weight", "norm.weight", "output.weight"]
    mapped = dict(zip(names, mapper.apply_list(names), strict=True))
    assert all(m.startswith(("model.", "lm_head.")) for m in mapped.values())
    p = "model.layers.5."
    assert mapped["layers.5.attention.wkv_a_with_mqa.qscale_weight"] == (
        f"{p}self_attn.kv_a_proj_with_mqa.weight_scale"
    )
    assert mapped["layers.5.attention.wq_b.qscale_act"] == (
        f"{p}self_attn.q_b_proj.input_scale"
    )
    assert mapped["layers.5.experts.1.w3.weight"] == f"{p}mlp.experts.1.up_proj.weight"
    assert mapped["layers.5.shared_experts.w2.qscale_weight"] == (
        f"{p}mlp.shared_experts.down_proj.weight_scale"
    )
    assert mapped["layers.5.gate.weight"] == f"{p}mlp.gate.weight"
    assert mapped["output.weight"] == "lm_head.weight"


@pytest.mark.parametrize("field", ["n_heads", "vocab_size"])
def test_tp8_plan_divides_released_shapes(field):
    assert RELEASED_PARAMS[field] % PLANS["tp8_ep8"]["tp"] == 0


def test_ep8_plan_divides_experts():
    assert RELEASED_PARAMS["moe"]["num_experts"] % PLANS["tp8_ep8"]["ep"] == 0


def test_tp8_ep8_plan_matches_its_snapshot():
    snapshot = (
        Path(plans_module.__file__).parent / "validation/plan_snapshots/tp8_ep8.json"
    )
    assert json.loads(snapshot.read_text()) == {"plan": "tp8_ep8", **PLANS["tp8_ep8"]}
