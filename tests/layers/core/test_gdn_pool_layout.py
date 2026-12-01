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

import pytest

from vllm_torchtpu.gdn_pool_layout import (
    derive_pooled_gdn_state_layout,
    gdn_recurrent_state_format,
    packed_fp8_ssm_rows,
    pooled_gdn_ssm_state_bytes,
)
from vllm_torchtpu.kernels.gdn.v3 import config as gdn_v3_config
from vllm_torchtpu.kernels.gdn.v3 import recurrent_state as recurrent_state_lib


@pytest.mark.parametrize(
    ("ssm_bytes", "conv_bytes", "ssm_tokens", "conv_tokens"),
    [
        pytest.param(512 * 1024, 12 * 1024, 512, 16, id="p4"),
        pytest.param(1024 * 1024, 24 * 1024, 1024, 32, id="d2"),
    ],
)
def test_qwen35_layout_includes_conv_tile_padding(
    ssm_bytes: int,
    conv_bytes: int,
    ssm_tokens: int,
    conv_tokens: int,
):
    layout = derive_pooled_gdn_state_layout(
        ssm_bytes=ssm_bytes,
        conv_bytes=conv_bytes,
        token_bytes=1024,
    )

    assert layout.ssm_tokens == ssm_tokens
    assert layout.conv_tokens == conv_tokens
    assert layout.required_tokens == ssm_tokens + conv_tokens
    assert layout.required_bytes == (ssm_tokens + conv_tokens) * 1024


@pytest.mark.parametrize(
    ("ssm_bytes", "conv_bytes", "token_bytes", "ssm_tokens", "conv_tokens"),
    [
        # Kimi-Linear TP8: the f32 KDA state (2**18 B) does not divide the
        # padded MLA token row (2**9 * 5 B); the last SSM row is padding.
        pytest.param(262144, 9216, 2560, 103, 4, id="kimi-linear-tp8"),
        # The conv tile no longer needs to divide the SSM region, so it may
        # exceed it in token count.
        pytest.param(3 * 1024, 12 * 1024, 1024, 3, 16, id="conv-wider-than-ssm"),
    ],
)
def test_layout_pads_states_to_token_rows(
    ssm_bytes: int,
    conv_bytes: int,
    token_bytes: int,
    ssm_tokens: int,
    conv_tokens: int,
):
    layout = derive_pooled_gdn_state_layout(
        ssm_bytes=ssm_bytes,
        conv_bytes=conv_bytes,
        token_bytes=token_bytes,
    )

    assert layout.ssm_tokens == ssm_tokens
    assert layout.conv_tokens == conv_tokens
    assert layout.ssm_tokens * token_bytes >= ssm_bytes
    assert layout.conv_tokens * token_bytes >= conv_bytes
    assert layout.required_tokens == ssm_tokens + conv_tokens


@pytest.mark.parametrize("num_v_heads", [1, 4, 6, 8, 12, 16, 24, 32, 64])
def test_packed_fp8_ssm_layout_matches_kernel_recurrent_state(num_v_heads: int):
    d_k, d_v = 128, 128
    expected_rows = recurrent_state_lib.packed_rows(
        gdn_v3_config.RecurrentStateFormat.FP8, num_v_heads, d_k
    )
    expected_bytes = recurrent_state_lib.slot_bytes(
        gdn_v3_config.RecurrentStateFormat.FP8, num_v_heads, d_k, d_v
    )

    assert packed_fp8_ssm_rows(num_v_heads, d_k) == expected_rows
    assert (
        pooled_gdn_ssm_state_bytes(
            num_v_heads=num_v_heads,
            head_k_dim=d_k,
            head_v_dim=d_v,
            recurrent_state_format="fp8",
        )
        == expected_bytes
    )


def test_packed_fp8_qwen38_64_heads_size_and_validation():
    assert packed_fp8_ssm_rows(64, 128) == 2112
    assert (
        pooled_gdn_ssm_state_bytes(
            num_v_heads=64,
            head_k_dim=128,
            head_v_dim=128,
            recurrent_state_format="fp8",
        )
        == 1_081_344
    )
    with pytest.raises(ValueError, match="multiple of 128"):
        pooled_gdn_ssm_state_bytes(
            num_v_heads=8, head_k_dim=128, head_v_dim=64, recurrent_state_format="fp8"
        )
    with pytest.raises(ValueError, match="multiple of 32"):
        packed_fp8_ssm_rows(8, 126)
    with pytest.raises(ValueError, match="multiple of 32"):
        packed_fp8_ssm_rows(8, 16)
    with pytest.raises(ValueError, match="Unsupported recurrent_state_format"):
        pooled_gdn_ssm_state_bytes(
            num_v_heads=8, head_k_dim=128, head_v_dim=128, recurrent_state_format="int4"
        )


def test_gdn_recurrent_state_format_validates_architecture(monkeypatch):
    monkeypatch.delenv("TPU_GDN_RECURRENT_STATE_FORMAT", raising=False)
    assert gdn_recurrent_state_format("KimiK3ForConditionalGeneration") is None

    monkeypatch.setenv("TPU_GDN_RECURRENT_STATE_FORMAT", "fp8")
    assert gdn_recurrent_state_format("Qwen3_5MoeForCausalLM") == "fp8"
    assert gdn_recurrent_state_format("Qwen4ExpForCausalLM") == "fp8"
    with pytest.raises(NotImplementedError, match="Qwen GDN architectures"):
        gdn_recurrent_state_format("KimiLinearForCausalLM")
    with pytest.raises(NotImplementedError, match="Qwen GDN architectures"):
        gdn_recurrent_state_format("KimiK3ForConditionalGeneration")
