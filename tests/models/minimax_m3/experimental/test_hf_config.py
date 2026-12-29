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
"""`hf_config` gives the served reference's view of the MiniMax M3 text
config under the legacy schema (vLLM <= 0.33) and the flat one
(transformers' MiniMaxM3VLTextConfig, vLLM >= 0.34)."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.minimax_m3.experimental import hf_config

SPARSE = {
    "use_sparse_attention": True,
    "sparse_attention_freq": [0, 1, 1, 0],
    "sparse_block_size": 128,
    "sparse_index_dim": 128,
    "sparse_num_index_heads": 4,
    "sparse_topk_blocks": 16,
    "sparse_local_block": 1,
    "sparse_score_type": "max",
    "sparse_init_block": 0,
}
MOE_FREQ = [0, 1, 1, 1]


def _legacy():
    return SimpleNamespace(
        sparse_attention_config=dict(SPARSE),
        moe_layer_freq=list(MOE_FREQ),
        hidden_act="swigluoai",
    )


def _flat():
    return SimpleNamespace(
        layer_types=[
            "full_attention",
            "minimax_m3_sparse",
            "minimax_m3_sparse",
            "full_attention",
        ],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        index_block_size=128,
        index_head_dim=128,
        index_n_heads=4,
        index_topk_blocks=16,
        index_local_blocks=1,
        hidden_act="silu",
        swiglu_alpha=1.702,
    )


def _transformers():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "MiniMaxM3VLTextConfig"):
        pytest.skip("transformers has no MiniMaxM3VLTextConfig")
    # The checkpoint's legacy fields, as config.json carries them.
    return transformers.MiniMaxM3VLTextConfig(
        num_hidden_layers=4,
        sparse_attention_config=dict(SPARSE),
        moe_layer_freq=list(MOE_FREQ),
        hidden_act="swigluoai",
    )


@pytest.mark.parametrize("make", [_legacy, _flat, _transformers])
def test_reference_view(make):
    config = make()
    assert hf_config.sparse_attention_config(config) == SPARSE
    assert hf_config.moe_layer_freq(config) == MOE_FREQ
    assert hf_config.hidden_act(config) == "swigluoai"


def test_plain_silu_and_no_sparse_attention():
    config = SimpleNamespace(hidden_act="silu", layer_types=["full_attention"])
    assert hf_config.hidden_act(config) == "silu"
    assert hf_config.sparse_attention_config(config) is None
