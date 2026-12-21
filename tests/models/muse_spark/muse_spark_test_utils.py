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
"""Tiny Muse Spark configurations shared by the text, multimodal and multichip
tests."""

from types import SimpleNamespace

import torch


def text_config(**overrides):
    values = dict(
        vocab_size=48,
        hidden_size=64,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        layer_rope_theta=[500000.0, 0.0],
        layer_types=["sliding_attention", "full_attention"],
        mlp_layer_types=["sparse", "sparse"],
        sliding_window=4,
        qk_scale_factor=1.5,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        num_experts_per_tok=2,
        num_local_experts=4,
        moe_hidden_size=32,
        moe_intermediate_size=32,
        output_multiplier=0.25,
        routed_scaling_factor=1.0,
        residual_gate_temperature=0.3,
        tie_word_embeddings=False,
        final_logit_softcapping=30.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def text_vllm_config(config, parallel=None, **model):
    from vllm.config.compilation import CompilationMode

    parallel_config = dict(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
        enable_expert_parallel=False,
        data_parallel_size=1,
        expert_placement_strategy="linear",
    )
    parallel_config.update(parallel or {})
    model_config = dict(
        hf_text_config=config,
        dtype=torch.bfloat16,
        max_model_len=64,
        quantization=None,
        enforce_eager=False,
    )
    model_config.update(model)
    return SimpleNamespace(
        model_config=SimpleNamespace(**model_config),
        parallel_config=SimpleNamespace(**parallel_config),
        load_config=SimpleNamespace(load_format="safetensors"),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        additional_config={},
        cache_config=None,
        quant_config=None,
    )


def vision_config():
    from vllm.transformers_utils.configs.muse_spark import MuseSparkVisionConfig

    return MuseSparkVisionConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        pos_emb_height=4,
        pos_emb_width=4,
        patch_size=2,
        patch_temporal=2,
        merge_size=2,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
        layer_types=["window_attention", "full_attention"],
    )
