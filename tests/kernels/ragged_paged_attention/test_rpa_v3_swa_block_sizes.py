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
"""Unit tests for RPA v3 SWA block-size capping and hybrid batched_rpa dispatch."""

from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3
from vllm_torchtpu.layers.adapter import attention as attn_adapter


@pytest.mark.parametrize("tpu_version", [6, 7])
def test_get_default_block_sizes_caps_swa_and_preserves_global(tpu_version: int):
    # Gemma 4 31B SWA: 4 Q heads / 2 KV heads per rank, head_dim=256, sw=1024.
    with patch.object(rpa_v3, "get_tpu_version", return_value=tpu_version):
        dec_global = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            actual_num_q_heads=4,
            actual_num_kv_heads=2,
            head_dim=256,
            page_size=64,
            max_num_tokens=64,
            max_num_seqs=64,
            pages_per_seq=512,
            case=rpa_v3.RpaCase.DECODE,
            sliding_window=None,
        )
        dec_swa = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            actual_num_q_heads=4,
            actual_num_kv_heads=2,
            head_dim=256,
            page_size=64,
            max_num_tokens=64,
            max_num_seqs=64,
            pages_per_seq=512,
            case=rpa_v3.RpaCase.DECODE,
            sliding_window=1024,
        )
        pre_swa = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            actual_num_q_heads=4,
            actual_num_kv_heads=2,
            head_dim=256,
            page_size=64,
            max_num_tokens=8192,
            max_num_seqs=64,
            pages_per_seq=512,
            case=rpa_v3.RpaCase.PREFILL,
            sliding_window=1024,
        )

    # Global decode keeps full peak bkv_sz (8192 on BF16 d=256).
    assert dec_global["bkv_sz"] >= 4096
    # SWA decode caps to (1, 2048, 1, 1024).
    assert dec_swa == {"bq_sz": 1, "bkv_sz": 2048, "bq_csz": 1, "bkv_csz": 1024}
    # SWA prefill caps bkv_sz <= 1024 and bkv_csz <= 512.
    assert pre_swa["bkv_sz"] <= 1024
    assert pre_swa["bkv_csz"] <= 512


def test_batched_rpa_routes_large_global_layers_to_rpa_v3_and_keeps_swa(monkeypatch):
    """Under PallasBatchedRPAAttentionBackendImpl, global d=512 layers route to
    RPA v3 while local SWA d=256 layers stay on batched_rpa."""
    dummy_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: attn_adapter.VllmKVCacheLayout.LBNHC
        ),
        speculative_config=None,
        additional_config={},
    )
    monkeypatch.setattr(attn_adapter, "get_current_vllm_config", lambda: dummy_cfg)
    monkeypatch.setattr(
        attn_adapter, "get_current_vllm_config_or_none", lambda: dummy_cfg
    )
    monkeypatch.setattr(
        attn_adapter, "unified_block_major_enabled", lambda _cfg: False
    )

    swa_impl = attn_adapter.PallasBatchedRPAAttentionBackendImpl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=1024,
        kv_cache_dtype="auto",
    )
    global_impl = attn_adapter.PallasBatchedRPAAttentionBackendImpl(
        num_heads=4,
        head_size=512,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    assert swa_impl._kernel_entry is attn_adapter._pallas_rpa_kernel_batched
    assert swa_impl._kernel_op_prefix == "pallas::rpa_kernel_batched"
    assert (
        global_impl._kernel_entry
        is attn_adapter.PallasAttentionBackendImpl._kernel_entry
    )
    assert (
        global_impl._kernel_op_prefix
        == attn_adapter.PallasAttentionBackendImpl._kernel_op_prefix
    )
