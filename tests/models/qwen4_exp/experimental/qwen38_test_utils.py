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
"""Checkpoint fixture values, kept out of production model defaults."""

from copy import deepcopy
from types import SimpleNamespace

_TEXT_CONFIG = {
    "norm_topk_prob": True,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
    "hidden_size": 2560,
    "num_hidden_layers": 48,
    "hc_count": 4,
    "hc_lowrank": 320,
    "vocab_size": 248320,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2560,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 20000000,
    "make_ngram_vocab_size_divisible_by": 128,
    "split_ngram_parts": 128,
    "eos_token_id": 248044,
    "rms_norm_eps": 1e-06,
    "hidden_act": "silu",
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "max_position_embeddings": 262144,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ],
    "attention_bias": False,
}


def q4exp_text_config(**overrides):
    values = deepcopy(_TEXT_CONFIG)
    values.update(overrides)
    return SimpleNamespace(**values)


def pin_plan(monkeypatch, variants=None, **features):
    """Pin `plan.value` to the unbound features (`variants.DEFAULTS`; updated by
    ``variants``, {slot: variant}), then ``features``. Returns the live feature
    dict; tests may edit it."""
    from vllm_torchtpu.models.qwen4_exp.experimental import plan

    values = plan.features(dict(variants or {}))
    values.update(features)
    monkeypatch.setattr(plan, "value", lambda name: values[name])
    return values


def set_features(monkeypatch, **values):
    """Serve these values for the test: plan features (`plan.value`, kernel and
    megakernel options) and the module constants of names no served config
    sets (on every imported experimental module that defines one)."""
    import importlib
    import sys

    from vllm_torchtpu.models.qwen4_exp.experimental import plan

    feats = {n: v for n, v in values.items() if n in plan._features}
    for name, value in feats.items():
        monkeypatch.setitem(plan._features, name, value)
    for module, keys in plan.KERNEL_OPTIONS.items():
        mod = importlib.import_module(module, plan.__package__)
        for key, feature in keys.items():
            if feature in feats:
                monkeypatch.setitem(mod._OPTIONS, key, feats[feature])
    consts = {n: v for n, v in values.items() if n not in feats}
    found = set()
    for name, mod in list(sys.modules.items()):
        if not name.startswith(plan.__package__) or mod is None:
            continue
        for const, value in consts.items():
            if const in vars(mod):
                monkeypatch.setattr(mod, const, value)
                found.add(const)
    missing = set(consts) - found
    assert not missing, f"no plan feature or module constant {sorted(missing)}"
