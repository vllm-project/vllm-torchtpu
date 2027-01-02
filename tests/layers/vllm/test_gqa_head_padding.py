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
"""Unit tests for the GQA query-head padding helpers."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.gqa_head_padding import (
    GqaPaddingSpec,
    compute_padded_gqa_heads,
    pad_o_proj_weight,
    pad_qkv_weight,
    update_gqa_head_padding_config,
)


def test_compute_padded_gqa_heads_fin_r1_7b():
    # Fin-R1-7B / Qwen2.5-7B has 28 Q heads and 4 KV heads (7 Q heads per KV head).
    # TP=1, 2, 4 divide 28 evenly -> no padding required.
    assert compute_padded_gqa_heads(28, 4, 1) == (28, 0, 0)
    assert compute_padded_gqa_heads(28, 4, 2) == (28, 0, 0)
    assert compute_padded_gqa_heads(28, 4, 4) == (28, 0, 0)

    # TP=8 does not divide 28, but divides 4 KV heads with 2 ranks per KV head ->
    # pads 7 Q heads/KV group up to 8 Q heads/KV group (32 total Q heads).
    assert compute_padded_gqa_heads(28, 4, 8) == (32, 7, 8)


def test_update_gqa_head_padding_config_scope():
    tp8_no_dcp = SimpleNamespace(
        tensor_parallel_size=8,
        decode_context_parallel_size=1,
    )
    tp8_with_dcp = SimpleNamespace(
        tensor_parallel_size=8,
        decode_context_parallel_size=2,
    )

    cfg = SimpleNamespace(
        model_arch_config=SimpleNamespace(
            total_num_attention_heads=28,
            head_size=128,
        ),
        get_total_num_kv_heads=lambda: 4,
    )
    # DCP > 1 is left untouched
    update_gqa_head_padding_config(cfg, tp8_with_dcp)
    assert cfg.model_arch_config.total_num_attention_heads == 28

    # DCP == 1 updates total_num_attention_heads to 32 idempotently
    update_gqa_head_padding_config(cfg, tp8_no_dcp)
    assert cfg.orig_total_num_attention_heads == 28
    assert cfg.model_arch_config.total_num_attention_heads == 32
    assert cfg.model_arch_config.head_size == 128

    update_gqa_head_padding_config(cfg, tp8_no_dcp)
    assert cfg.orig_total_num_attention_heads == 28
    assert cfg.model_arch_config.total_num_attention_heads == 32


def test_pad_helpers_reject_unsupported_shapes():
    head_dim = 16
    hidden_size = 64
    spec = GqaPaddingSpec(
        num_kv_heads=4, orig_q_per_kv=7, padded_q_per_kv=8, head_dim=head_dim
    )
    q_param = SimpleNamespace(output_dim=0)
    o_param = SimpleNamespace(input_dim=1)

    # o_proj params without input_dim are passed through unchanged.
    o_w = torch.randn(hidden_size, 28 * head_dim)
    assert pad_o_proj_weight(SimpleNamespace(), o_w, spec) is o_w

    # Widths other than head_dim (wrong head count, packed/quantized layouts)
    # raise instead of being silently mis-padded.
    bad_tensors = [
        (q_param, torch.randn(13 * head_dim, hidden_size), "q"),
        (q_param, torch.randn(28 * (head_dim // 8), hidden_size), "q"),
        (q_param, torch.randn(13 * head_dim, hidden_size), None),
    ]
    for param, tensor, shard_id in bad_tensors:
        with pytest.raises(ValueError, match="Unsupported"):
            pad_qkv_weight(param, tensor, shard_id, spec)
    with pytest.raises(ValueError, match="Unsupported"):
        pad_o_proj_weight(o_param, torch.randn(hidden_size, 13 * head_dim), spec)
