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
"""MiMo-V2-Flash's V head narrower than K: padded in, sliced out."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.mimo_v2_flash.adapter.attention import (
    MiMoV2FlashAttentionBackendImpl,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

_TOKENS, _HEADS, _HEAD, _HEAD_V = 5, 2, 192, 128


def _fake_kernel(_kv_cache, query, key, value, *_args):
    """Checks the padding, and returns each query head its KV head's V."""
    assert key.shape[-1] == value.shape[-1] == _HEAD
    assert not value[..., _HEAD_V:].any()
    return value.expand(-1, query.shape[1], -1)


@pytest.mark.tpu_test
@pytest.mark.parametrize("flat", [False, True])
def test_narrower_v_is_padded_and_sliced(vllm_config_context, flat):
    impl = MiMoV2FlashAttentionBackendImpl(
        num_heads=_HEADS,
        head_size=_HEAD,
        scale=_HEAD**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bf16",
    )
    query = torch.randn(_TOKENS, _HEADS, _HEAD)
    key = torch.randn(_TOKENS, 1, _HEAD)
    value = torch.randn(_TOKENS, 1, _HEAD_V)
    output = torch.empty(_TOKENS, _HEADS, _HEAD_V)
    if flat:
        query, key, value, output = (t.flatten(1) for t in (query, key, value, output))
    metadata = AttentionMetadata(
        input_positions=torch.arange(_TOKENS, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        seq_lens=torch.tensor([_TOKENS], dtype=torch.int32),
        query_start_loc=torch.tensor([0, _TOKENS], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    with (
        patch.object(
            MiMoV2FlashAttentionBackendImpl,
            "_build_rpa_kernel",
            return_value=_fake_kernel,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.attention.synchronize_tensors",
            lambda *_args, **_kwargs: None,
        ),
        set_vllm_model_wrapper_context(mesh=MagicMock()),
    ):
        out = impl.forward(
            layer=MagicMock(_k_scale_float=1.0, _v_scale_float=1.0),
            query=query,
            key=key,
            value=value,
            kv_cache=torch.zeros(
                PallasAttentionBackend.get_kv_cache_shape(
                    4, 16, 1, _HEAD, torch.bfloat16
                ),
                dtype=torch.bfloat16,
            ),
            attn_metadata=metadata,
            output=output,
        )
    want = value.reshape(_TOKENS, 1, _HEAD_V).expand(-1, _HEADS, -1)
    if flat:
        want = want.flatten(1)
    assert out.shape == want.shape
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(output, want)
