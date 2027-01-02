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
"""Hy4-Flash's DFly settings and speculator config."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.hy_v4_flash import dfly_config
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashConfig
from vllm_torchtpu.models.hy_v4_flash.dfly_config import (
    DFlySettings,
    HYV4FlashDFlyConfig,
)

# Sparse layers 0, 2, 3 and 5; 1 and 4 slide.
LAYER_TYPES = ["sparse", "sliding_attention", "sparse", "sparse"]
LAYER_TYPES += ["sliding_attention", "sparse"]
# As the checkpoint's: 512 selected groups of 4 keys.
DFLY = {
    "dfly_block_size": 6,
    "dfly_num_hidden_layers": 2,
    "dfly_target_kv_layers": [3, 5],
    "dfly_target_index_layer": [3, 5],
    "dfly_target_index_topk": 2048,
    "dfly_mask_token_id": 999,
    "dfly_mtp_fusion": "slot0",
    "dfly_enable_hidden_correction": True,
    "dfly_context_local_window": None,
}


def _config(**dfly):
    text = {
        "layer_types": LAYER_TYPES,
        "rope_parameters": {
            "sparse": {"rope_type": "default", "rope_theta": 1e7},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        },
        "vocab_size": 1000,
        "hidden_size": 64,
        "compressed_indexer_group_topk": 512,
        "compressed_indexer_compress_ratio": 4,
    }
    return HYV4FlashConfig(text_config=text, **{**DFLY, **dfly})


def test_reads_the_checkpoint_settings():
    settings = DFlySettings.from_config(_config())
    assert settings == DFlySettings(
        block_size=6,
        kv_layers=(3, 5),
        index_layers=(3, 5),
        mask_token_id=999,
        ffn_width=None,
        hidden_correction_width=64,
        post_proj_norm=True,
    )
    assert settings.num_layers == 2


def test_one_index_layer_serves_every_draft_layer():
    settings = DFlySettings.from_config(_config(dfly_target_index_layer=2))
    assert settings.index_layers == (2, 2)


@pytest.mark.parametrize(
    ("dfly", "error", "match"),
    [
        ({"dfly_block_size": None}, ValueError, "no DFly drafter"),
        ({"dfly_block_size": 1}, ValueError, "no DFly drafter"),
        ({"dfly_target_kv_layers": [3, 4]}, ValueError, "layer 4 is not a sparse"),
        ({"dfly_target_index_layer": [1, 5]}, ValueError, "layer 1 is not a sparse"),
        ({"dfly_target_kv_layers": [5, 5]}, ValueError, "distinct"),
        ({"dfly_target_kv_layers": [3]}, ValueError, "one target layer per"),
        ({"dfly_mask_token_id": 1000}, ValueError, "outside the vocabulary"),
        ({"dfly_intermediate_size": 0}, ValueError, "positive integers"),
        ({"dfly_attn_post_proj_norm": "yes"}, ValueError, "boolean"),
        ({"dfly_target_index_topk": 1024}, NotImplementedError, "2048 selected"),
        ({"dfly_context_local_window": 64}, NotImplementedError, "local_window"),
        ({"dfly_mtp_fusion": "all"}, NotImplementedError, "mtp_fusion"),
    ],
)
def test_rejects_settings_the_tpu_port_does_not_run(dfly, error, match):
    with pytest.raises(error, match=match):
        DFlySettings.from_config(_config(**dfly))


def _spec(num_speculative_tokens=None, model="ckpt", draft_tp=None):
    return SimpleNamespace(
        model=model,
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(hf_config=_config()),
        target_model_config=SimpleNamespace(model="ckpt"),
        target_parallel_config=SimpleNamespace(tensor_parallel_size=8),
    )


@pytest.mark.parametrize("given", [None, 5])
def test_drafts_one_token_less_than_the_block(given):
    spec = _spec(given)
    HYV4FlashDFlyConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == 5


@pytest.mark.parametrize("given", [7, dfly_config.MAX_DRAFTS])
def test_drafts_past_the_block_up_to_the_most(given):
    spec = _spec(given)
    HYV4FlashDFlyConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == given


@pytest.mark.parametrize("given", [3, dfly_config.MAX_DRAFTS + 1])
def test_rejects_another_draft_count(given):
    with pytest.raises(ValueError, match="dfly_block_size - 1 = 5 to 13"):
        HYV4FlashDFlyConfig.resolve_num_speculative_tokens(_spec(given))


def test_the_draft_is_the_target_checkpoint_at_its_tensor_parallel_size():
    assert HYV4FlashDFlyConfig.default_model(_spec()) == "ckpt"
    overrides = HYV4FlashDFlyConfig.transformers_backend_hf_overrides(_spec())
    assert overrides == {"architectures": [dfly_config.DRAFT_ARCHITECTURE]}
    HYV4FlashDFlyConfig.adapt_draft_model_config(_spec(draft_tp=8))
    with pytest.raises(ValueError, match="target checkpoint"):
        HYV4FlashDFlyConfig.adapt_draft_model_config(_spec(model="other"))
    with pytest.raises(ValueError, match="tensor parallel size"):
        HYV4FlashDFlyConfig.adapt_draft_model_config(_spec(draft_tp=1))


def test_register_makes_the_method_build_the_dfly_config(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode import speculator_config

    monkeypatch.setattr(speculator_config, "_CUSTOM_CONFIGS", {})
    dfly_config.register_dfly_method()
    got = speculator_config.get_custom_speculator_config_class("dfly")
    assert got is HYV4FlashDFlyConfig
    assert got.base_method == "dflash"
