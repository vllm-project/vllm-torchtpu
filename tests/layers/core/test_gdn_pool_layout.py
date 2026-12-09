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
    GRANULE_BYTES,
    derive_pooled_gdn_state_layout,
    granule_aligned_tokens,
)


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


@pytest.mark.parametrize(
    ("token_bytes", "run_tokens"),
    [
        pytest.param(1024, 1, id="bf16-qwen35"),
        pytest.param(512, 1, id="fp8-qwen35"),
        pytest.param(2560, 1, id="kimi-mla-row"),
        # Per-token FP4, Qwen3.5 at TP=8: (128 B FP4 + 2 B scale, padded to
        # 160 B) for each of K and V.
        pytest.param(320, 8, id="fp4-qwen35"),
        # One KV head of head_dim 128: (64 B + 2 B, padded to 96 B) x 2.
        pytest.param(192, 8, id="fp4-hd128"),
    ],
)
def test_granule_aligned_tokens(token_bytes: int, run_tokens: int):
    assert granule_aligned_tokens(token_bytes) == run_tokens
    assert run_tokens * token_bytes % GRANULE_BYTES == 0


def test_layout_aligns_regions_for_rows_narrower_than_a_granule():
    """A per-token FP4 row (320 B) is not whole granules. The regions are
    sized in 8-token runs (2560 B) so each still ends on a granule boundary,
    with the same SSM padding and power-of-two conv rule per run."""
    ssm_bytes, conv_bytes, token_bytes = 1024 * 1024, 48 * 1024, 320

    layout = derive_pooled_gdn_state_layout(
        ssm_bytes=ssm_bytes, conv_bytes=conv_bytes, token_bytes=token_bytes
    )

    # SSM: ceil(1 MiB / 2560 B) = 410 runs. Conv: 48 KiB needs 19.2 runs,
    # rounded up to 32.
    assert layout.ssm_tokens == 410 * 8
    assert layout.conv_tokens == 32 * 8
    for tokens in (layout.ssm_tokens, layout.conv_tokens):
        assert tokens * token_bytes % GRANULE_BYTES == 0
    assert layout.ssm_tokens * token_bytes >= ssm_bytes
    assert layout.conv_tokens * token_bytes >= conv_bytes
    assert layout.ssm_granules == layout.ssm_tokens * token_bytes // GRANULE_BYTES
