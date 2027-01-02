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
"""Hy4-Flash configs: the HF config registration."""

import pytest
from transformers import AutoConfig

from vllm_torchtpu.models.hy_v4_flash import config


def test_transformers_reads_the_checkpoint_model_type_with_the_tpu_config():
    config.register_hy_v4_flash_config()
    made = AutoConfig.for_model(
        "hy_v4_flash",
        text_config={"layer_types": ["sparse", "sliding_attention"]},
    )
    assert isinstance(made, config.HYV4FlashConfig)
    assert made.get_text_config().layer_types == [
        config.SPARSE_ATTENTION,
        config.SLIDING_ATTENTION,
    ]


@pytest.mark.parametrize("limit", [None, 10.0])
def test_text_config_keeps_the_swiglu_limit(limit):
    text = {} if limit is None else {"swiglu_limit": limit}
    assert config.HYV4FlashConfig(text_config=text).text_config.swiglu_limit == limit


def test_overrides_name_the_model_at_the_top_level():
    """A draft's (or `--hf-overrides`') architectures replace the model's;
    other keys the backbone has go to the backbone."""
    made = config.HYV4FlashConfig(text_config={})
    made.update({"architectures": ["Draft"], "swiglu_limit": 7.0, "extra": 1})
    assert made.architectures == ["Draft"]
    assert made.text_config.swiglu_limit == 7.0
    assert made.extra == 1
