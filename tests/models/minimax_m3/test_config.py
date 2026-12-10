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
"""MiniMax M3 config fields under the checkpoint's and transformers' schemas."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.minimax_m3.config import MiniMaxM3Fields

_LAYERS = 6
_FREQ = [0, 0, 1, 1, 1, 1]
_COMMON = {
    "num_hidden_layers": _LAYERS,
    "head_dim": 128,
    "intermediate_size": 3072,
    "swiglu_limit": 7.0,
    "swiglu_alpha": 1.702,
}
_WANT = MiniMaxM3Fields(
    sparse_layers=(False, False, True, True, True, True),
    moe_layers=(False, False, True, True, True, True),
    index_heads=4,
    index_head_dim=128,
    block_size=128,
    topk_blocks=16,
    local_blocks=1,
    rope_theta=5e6,
    partial_rotary_factor=0.5,
    swiglu_limit=7.0,
    swiglu_alpha=1.702,
    swiglu_beta=1.0,
    shared_intermediate_size=3072,
)


def _checkpoint_schema(**sparse_overrides) -> SimpleNamespace:
    """The config.json text_config form."""
    sparse = {
        "sparse_attention_freq": _FREQ,
        "sparse_disable_index_value": _FREQ,
        "sparse_num_index_heads": 4,
        "sparse_index_dim": 128,
        "sparse_block_size": 128,
        "sparse_topk_blocks": 16,
        "sparse_local_block": 1,
        "sparse_init_block": 0,
        "sparse_score_type": "max",
        **sparse_overrides,
    }
    return SimpleNamespace(
        **_COMMON,
        sparse_attention_config=sparse,
        moe_layer_freq=_FREQ,
        rope_theta=5e6,
        partial_rotary_factor=0.5,
        n_shared_experts=1,
    )


def test_checkpoint_schema():
    assert MiniMaxM3Fields.from_config(_checkpoint_schema()) == _WANT


def test_transformers_schema():
    config = SimpleNamespace(
        **_COMMON,
        layer_types=["minimax_m3_sparse" if f else "full_attention" for f in _FREQ],
        mlp_layer_types=["sparse" if f else "dense" for f in _FREQ],
        index_n_heads=4,
        index_head_dim=128,
        index_block_size=128,
        index_topk_blocks=16,
        index_local_blocks=1,
        rope_parameters={"rope_theta": 5e6},
        rotary_dim=64,
        shared_intermediate_size=3072,
    )
    assert MiniMaxM3Fields.from_config(config) == _WANT


@pytest.mark.parametrize(
    "override",
    [
        {"sparse_score_type": "mean"},
        {"sparse_init_block": 1},
        {"sparse_disable_index_value": [0] * _LAYERS},
    ],
)
def test_unsupported_sparse_settings_refused(override):
    with pytest.raises(NotImplementedError):
        MiniMaxM3Fields.from_config(_checkpoint_schema(**override))
