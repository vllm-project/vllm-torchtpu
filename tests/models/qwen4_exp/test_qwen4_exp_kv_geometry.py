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
"""Folded fp8 KV page geometry of the Qwen4Exp attention caches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from transformers import Qwen4ExpTextConfig
from vllm.config import CacheConfig, DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.models.qwen4_exp.kernels.ple_state import (
    pages_per_block,
    read_states,
    write_states,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.layout import (
    expected_shape,
    kv_nhd,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    folded_fp8_kv_geometry,
)
from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM
from vllm_torchtpu.platforms.tpu_block_size_utils import (
    update_tpu_block_size_and_slot_config,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
# Checkpoint attention / GDN / PLE fields that size the KV and state pools.
_CKPT = {
    "hidden_size": 2560,
    "hc_count": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
}


@pytest.mark.parametrize(
    ("num_kv_heads", "head_dim", "dtype", "layout", "expected"),
    [
        (1, 256, FP8, KVCacheLayout.LBNHC, (2, 128)),
        (2, 256, torch.float8_e5m2, KVCacheLayout.BLNHC, (4, 128)),
        (1, 512, FP8, KVCacheLayout.LBNHC, (4, 128)),
        (1, 256, BF16, KVCacheLayout.LBNHC, None),
        (1, 256, torch.uint8, KVCacheLayout.LBNHC, None),
        (1, 128, FP8, KVCacheLayout.LBNHC, None),
        (1, 192, FP8, KVCacheLayout.LBNHC, None),
        (1, 256, FP8, KVCacheLayout.LBHNC, None),
    ],
)
def test_folded_fp8_kv_geometry(
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    layout: KVCacheLayout,
    expected: tuple[int, int] | None,
) -> None:
    geometry = folded_fp8_kv_geometry(
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_cache_dtype=dtype,
        kv_layout=layout,
    )
    assert geometry == expected
    if geometry is not None:
        # The backend page of the folded geometry is kv_nhd(fold_lanes=True).
        page = PallasAttentionBackend.get_kv_cache_shape(1, 16, *geometry, dtype)
        layout_shape = expected_shape(
            kv_nhd(dtype), t=16, h_kv=num_kv_heads, g=1, d=head_dim
        )
        assert page[1:] == layout_shape


def _vllm_config(tp: int, cache_dtype: str) -> SimpleNamespace:
    """Config view read by the KV geometry hook and TPU block sizing."""
    hf_config = SimpleNamespace(**_CKPT)
    model_config = SimpleNamespace(
        is_hybrid=True,
        architecture="Qwen4ExpForCausalLM",
        hf_text_config=hf_config,
        dtype=BF16,
        get_num_attention_heads=lambda pc: 24 // pc.tensor_parallel_size,
        get_num_kv_heads=lambda pc: max(1, 2 // pc.tensor_parallel_size),
        get_head_size=lambda: 256,
    )
    cache_config = SimpleNamespace(
        block_size=16,
        user_specified_block_size=False,
        mamba_block_size=16,
        mamba_cache_mode="align",
        mamba_page_size_padded=None,
        cache_dtype=cache_dtype,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="float32",  # The checkpoint's mamba_ssm_dtype.
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
    )
    return SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, prefill_context_parallel_size=1
        ),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize(
    ("cache_dtype", "kv_dtype", "page", "bytes_per_token"),
    [("fp8", FP8, (1, 4, 128), 512), ("auto", BF16, (1, 2, 256), 1024)],
)
def test_attention_caches_register_the_hook_geometry(
    monkeypatch: pytest.MonkeyPatch,
    tp: int,
    cache_dtype: str,
    kv_dtype: torch.dtype,
    page: tuple[int, int, int],
    bytes_per_token: int,
) -> None:
    for mod in (parallel_state, vllm_linear, vllm_parameter, attn_mod):
        monkeypatch.setattr(
            mod, "get_tensor_model_parallel_rank", lambda: 0, raising=False
        )
        monkeypatch.setattr(
            mod, "get_tensor_model_parallel_world_size", lambda: tp, raising=False
        )
    ple_fields = ("hc_count", "ple_conv_kernel_size", "ngram_size")
    cfg = Qwen4ExpTextConfig(
        **{k: v for k, v in _CKPT.items() if k not in ple_fields},
        vocab_size=512,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
        },
        max_position_embeddings=8192,
    )
    cache_cfg = CacheConfig(cache_dtype=cache_dtype, block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=BF16, max_model_len=8192, hf_text_config=cfg, hf_config=cfg
        ),
    )
    vllm_rope._ROPE_DICT.clear()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        torch.set_default_dtype(BF16)
        try:
            layer = attn_mod.Qwen4ExpAttention(
                cfg,
                model_config=model_cfg,
                cache_config=cache_cfg,
                quant_config=None,
                prefix="model.layers.0.self_attn",
            )
        finally:
            vllm_rope._ROPE_DICT.clear()
            torch.set_default_dtype(torch.float32)

    assert layer.indexer is not None
    hook = Qwen4ExpForCausalLM.get_attention_kv_cache_geometry_from_config(
        cast("VllmConfig", _vllm_config(tp, cache_dtype))
    )
    for cache in (layer.attn, layer.indexer.index_cache):
        geometry = (cache.num_kv_heads, cache.head_size)
        assert geometry == (hook or (layer.num_kv_heads, layer.head_dim))
        shape = PallasAttentionBackend.get_kv_cache_shape(3, 16, *geometry, kv_dtype)
        assert shape == (3, 16, *page)
        assert (
            PallasAttentionBackend.get_kv_cache_page_size_bytes(1, *geometry, kv_dtype)
            == bytes_per_token
        )


class _PallasBackendForFit(PallasAttentionBackend):
    @staticmethod
    def get_min_page_size(_vllm_config: object) -> int:
        return 16


@pytest.mark.parametrize(("tp", "block_size"), [(2, 3200), (4, 1600), (8, 800)])
def test_folded_fp8_block_holds_the_checkpoint_ple_state(
    tp: int, block_size: int
) -> None:
    vllm_config = _vllm_config(tp, "fp8")
    with patch(
        "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
        return_value=(Qwen4ExpForCausalLM, None),
    ):
        update_tpu_block_size_and_slot_config(
            cast("VllmConfig", vllm_config), _PallasBackendForFit
        )
    # fp32 SSM + pooled conv rows at 512 B per token set the block.
    assert vllm_config.cache_config.block_size == block_size
    assert vllm_config.cache_config.mamba_page_size_padded == block_size * 512

    # One PLE state per block: the (9, 10240) bf16 conv window plus two
    # context ids, nibble-encoded in the fp8 pool, needs 721 token rows.
    pool_shape = PallasAttentionBackend.get_kv_cache_shape(2, block_size, 2, 128, FP8)
    assert pool_shape == (2, block_size, 1, 4, 128)
    per_block = pages_per_block(pool_shape=pool_shape, block_size=block_size)
    window_shape = (
        (_CKPT["ple_conv_kernel_size"] - 1) * _CKPT["ngram_size"],
        _CKPT["hidden_size"] * _CKPT["hc_count"],
    )
    rng = np.random.default_rng(0)
    window = jnp.asarray(rng.standard_normal((1, *window_shape)), jnp.bfloat16)
    context = jnp.asarray([[7, 8]], jnp.int32)
    blocks = jnp.asarray([1], jnp.int32)
    pool = write_states(
        pool=jnp.zeros(pool_shape, jnp.float8_e4m3fn),
        block_ids=blocks,
        window=window,
        context=context,
        pages_per_block=per_block,
    )
    got_window, got_context = read_states(
        pool=pool,
        block_ids=blocks,
        pages_per_block=per_block,
        window_shape=window_shape,
        window_dtype=jnp.bfloat16,
        context_len=_CKPT["ngram_size"] - 1,
    )
    np.testing.assert_array_equal(np.asarray(got_window), np.asarray(window))
    np.testing.assert_array_equal(np.asarray(got_context), np.asarray(context))
