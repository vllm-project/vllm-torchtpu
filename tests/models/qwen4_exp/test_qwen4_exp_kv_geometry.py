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

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from transformers import Qwen4ExpTextConfig
from vllm.config import CacheConfig, DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.distributed import parallel_state
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import select_common_block_size

from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasBatchedRPAAttentionBackend,
)
from vllm_torchtpu.models.qwen4_exp.adapter import dense_attn as dense_attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.layout import (
    expected_shape,
    kv_nhd,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    CoreAttn,
    folded_fp8_kv_geometry,
    tokamax_qsa_page_geometry_ok,
)
from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM
from vllm_torchtpu.platforms.tpu_block_size_utils import (
    update_tpu_block_size_and_slot_config,
)
from vllm_torchtpu.runner.kv_cache_qsa import QsaSideCacheOwner, index_pool_shape

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_torchtpu.models.qwen4_exp.layers.attention.attention import (
        Qwen4ExpAttention,
    )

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
_PLE_FIELDS = ("hc_count", "ple_conv_kernel_size", "ngram_size")
# dense_max_model_len = (indexer_budget // ratio + 1) * ratio - 1 = 2051;
# the dense case picks 2048 to stay under that threshold.
_DENSE_MAX_MODEL_LEN = 2048
_SPARSE_MAX_MODEL_LEN = 8192


def _text_config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        **{k: v for k, v in _CKPT.items() if k not in _PLE_FIELDS},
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


@pytest.mark.parametrize(
    ("num_kv_heads", "head_dim", "dtype", "layout", "expected"),
    [
        (1, 256, FP8, KVCacheLayout.LBNHC, (2, 128)),
        (2, 256, FP8, KVCacheLayout.LBNHC, (4, 128)),
        (1, 256, FP8, KVCacheLayout.BLNHC, None),
        (1, 512, FP8, KVCacheLayout.LBNHC, (4, 128)),
        (2, 256, torch.float8_e5m2, KVCacheLayout.LBNHC, None),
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


def _vllm_config(
    tp: int,
    cache_dtype: str,
    *,
    registry: VllmConfig,
    ssm_dtype: str = "float32",  # The checkpoint's mamba_ssm_dtype.
    num_speculative_tokens: int = 0,
) -> SimpleNamespace:
    """Config view TPU block sizing reads, with the layers ``registry`` holds."""
    text_config = _text_config()
    model_config = SimpleNamespace(
        is_hybrid=True,
        architecture="Qwen4ExpForCausalLM",
        hf_text_config=text_config,
        hf_config=text_config,
        dtype=BF16,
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
        mamba_ssm_cache_dtype=ssm_dtype,
    )
    return SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, prefill_context_parallel_size=1
        ),
        compilation_config=registry.compilation_config,
        kv_transfer_config=None,
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
            if num_speculative_tokens > 0
            else None
        ),
    )


def _build_layer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tp: int,
    cache_dtype: str,
    max_model_len: int,
    batched_rpa: bool,
    backend: AttentionBackendEnum | None,
    tokamax_qsa: bool = False,
    tokamax_qsa_op: bool = False,
) -> tuple[Qwen4ExpAttention, VllmConfig]:
    """A real layer and the config whose forward context it registers into.

    ``backend`` is ``--attention-backend`` (None: the default FLASH_ATTN).
    """
    monkeypatch.setattr(attn_mod, "load_batched_rpa_op", lambda: None)
    monkeypatch.setattr(
        attn_mod,
        "load_tokamax_qsa_op",
        lambda: (lambda *_a, **_kw: None) if tokamax_qsa_op else None,
    )
    for mod in (parallel_state, vllm_linear, vllm_parameter, attn_mod):
        monkeypatch.setattr(
            mod, "get_tensor_model_parallel_rank", lambda: 0, raising=False
        )
        monkeypatch.setattr(
            mod, "get_tensor_model_parallel_world_size", lambda: tp, raising=False
        )
    cfg = _text_config()
    cache_cfg = CacheConfig(cache_dtype=cache_dtype, block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    model_cfg = SimpleNamespace(
        dtype=BF16, max_model_len=max_model_len, hf_text_config=cfg, hf_config=cfg
    )
    registry = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(backend=backend),
    )
    vllm_rope._ROPE_DICT.clear()
    with set_current_vllm_config(registry):
        torch.set_default_dtype(BF16)
        try:
            layer = attn_mod.Qwen4ExpAttention(
                cfg,
                model_config=cast("ModelConfig", model_cfg),
                cache_config=cache_cfg,
                quant_config=None,
                prefix="model.layers.0.self_attn",
                attn_batched_rpa=batched_rpa,
                attn_tokamax_qsa=tokamax_qsa,
            )
        finally:
            vllm_rope._ROPE_DICT.clear()
            torch.set_default_dtype(torch.float32)
    return layer, registry


def _derive_block(
    monkeypatch: pytest.MonkeyPatch,
    layer: Qwen4ExpAttention,
    registry: VllmConfig,
    *,
    tp: int,
    cache_dtype: str,
    ssm_dtype: str = "float32",
    num_speculative_tokens: int = 0,
) -> tuple[SimpleNamespace, int]:
    """TPU block sizing on the layer's backend: its cache config and the
    kernel page vLLM picks for that block (the page Batched RPA reads)."""
    backend_cls = cast("type[PallasAttentionBackend]", layer.attn.get_attn_backend())
    monkeypatch.setattr(backend_cls, "get_min_page_size", staticmethod(lambda _: 16))
    vllm_config = _vllm_config(
        tp,
        cache_dtype,
        registry=registry,
        ssm_dtype=ssm_dtype,
        num_speculative_tokens=num_speculative_tokens,
    )
    with (
        set_current_vllm_config(registry),
        patch(
            "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
            return_value=(Qwen4ExpForCausalLM, None),
        ),
    ):
        update_tpu_block_size_and_slot_config(
            cast("VllmConfig", vllm_config), backend_cls
        )
        block_size = vllm_config.cache_config.block_size
        kernel_page = select_common_block_size(block_size, [backend_cls], [None])
    return vllm_config.cache_config, kernel_page


def _assert_batched_rpa_accepts_page(page: int) -> None:
    """Runs the adapter's own runtime check on a pool of ``page``-token pages."""
    pool = torch.empty((1, page, 1, 2, 256), dtype=BF16, device="meta")
    dense_attn_mod._validate_batched_rpa_inputs(
        kv_cache=pool, k_dtype=BF16, k_scale=None, v_scale=None
    )


# Per TP: (registered geometry, page per token, bytes per token). TP=1 holds
# Qwen3.8's 2 KV heads per rank, TP=8 one.
_EXPECTED_PAGES = {
    (1, "folded"): ((4, 128), (2, 4, 128), 1024),
    (8, "folded"): ((2, 128), (1, 4, 128), 512),
    (1, "fp8"): ((2, 256), (1, 4, 256), 1024),
    (8, "fp8"): ((1, 256), (1, 4, 256), 1024),
    (1, "bf16"): ((2, 256), (2, 2, 256), 2048),
    (8, "bf16"): ((1, 256), (1, 2, 256), 1024),
}


@pytest.mark.parametrize("tp", [1, 8])
@pytest.mark.parametrize(
    (
        "cache_dtype",
        "max_model_len",
        "batched_rpa",
        "tokamax_qsa",
        "tokamax_qsa_op",
        "backend",
        "core",
        "page",
    ),
    [
        # Batched RPA on a hybrid checkpoint runs on --attention-backend CUSTOM;
        # only dense e4m3 there reads (and registers) the folded page.
        (
            "fp8",
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            False,
            AttentionBackendEnum.CUSTOM,
            CoreAttn.BATCHED_RPA,
            "folded",
        ),
        (
            "auto",
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            False,
            AttentionBackendEnum.CUSTOM,
            CoreAttn.BATCHED_RPA,
            "bf16",
        ),
        # Layers that never run Batched RPA keep the default backend.
        (
            "fp8",
            _DENSE_MAX_MODEL_LEN,
            False,
            False,
            False,
            None,
            CoreAttn.RPA_V3,
            "fp8",
        ),
        (
            "fp8_e5m2",
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            False,
            None,
            CoreAttn.RPA_V3,
            "fp8",
        ),
        # Sparse QSA folds e4m3 only when opted into tpu_attn_tokamax_qsa and
        # the tokamax qsa_attention op is available, on both FLASH_ATTN and
        # CUSTOM; it stays unfolded by default, when the op is absent, or for
        # bf16 / e5m2.
        (
            "fp8",
            _SPARSE_MAX_MODEL_LEN,
            False,
            True,
            True,
            None,
            CoreAttn.QSA,
            "folded",
        ),
        (
            "fp8",
            _SPARSE_MAX_MODEL_LEN,
            True,
            True,
            True,
            AttentionBackendEnum.CUSTOM,
            CoreAttn.QSA,
            "folded",
        ),
        ("fp8", _SPARSE_MAX_MODEL_LEN, False, False, True, None, CoreAttn.QSA, "fp8"),
        ("fp8", _SPARSE_MAX_MODEL_LEN, True, True, False, None, CoreAttn.QSA, "fp8"),
        ("auto", _SPARSE_MAX_MODEL_LEN, False, True, True, None, CoreAttn.QSA, "bf16"),
        (
            "fp8_e5m2",
            _SPARSE_MAX_MODEL_LEN,
            False,
            True,
            True,
            None,
            CoreAttn.QSA,
            "fp8",
        ),
    ],
)
def test_registered_layer_drives_the_block_size_page(
    monkeypatch: pytest.MonkeyPatch,
    tp: int,
    cache_dtype: str,
    max_model_len: int,
    batched_rpa: bool,
    tokamax_qsa: bool,
    tokamax_qsa_op: bool,
    backend: AttentionBackendEnum | None,
    core: CoreAttn,
    page: str,
) -> None:
    folded = page == "folded"
    geometry, page_per_token, bytes_per_token = _EXPECTED_PAGES[tp, page]
    layer, registry = _build_layer(
        monkeypatch,
        tp=tp,
        cache_dtype=cache_dtype,
        max_model_len=max_model_len,
        batched_rpa=batched_rpa,
        backend=backend,
        tokamax_qsa=tokamax_qsa,
        tokamax_qsa_op=tokamax_qsa_op,
    )
    assert layer.plan.core_attn is core
    expected_backend = (
        PallasBatchedRPAAttentionBackend
        if backend is AttentionBackendEnum.CUSTOM
        else PallasAttentionBackend
    )
    assert layer.attn.get_attn_backend() is expected_backend
    assert layer.plan.kv_cache_geometry == (geometry if folded else None)
    assert layer.kv_fold_active is folded
    logical = (layer.num_kv_heads, layer.head_dim)
    assert logical == (max(1, 2 // tp), 256)
    registered = (layer.attn.num_kv_heads, layer.attn.head_size)
    assert registered == geometry
    assert layer.attn.num_heads == (2 if folded else 1) * layer.num_heads
    if core is CoreAttn.QSA:
        # Sparse layers attach compact side-cache owners targeting main's pool.
        assert layer.indexer is not None
        assert isinstance(layer.indexer, QsaSideCacheOwner)
        assert layer.indexer.main_attn_layer_name == layer.attn.layer_name
    else:
        assert layer.indexer is None

    # Block sizing reads the registered layer's page.
    cache_config, kernel_page = _derive_block(
        monkeypatch, layer, registry, tp=tp, cache_dtype=cache_dtype
    )
    if core is CoreAttn.BATCHED_RPA:
        _assert_batched_rpa_accepts_page(kernel_page)
    pool = PallasAttentionBackend.get_kv_cache_shape(
        3, cache_config.block_size, *registered, layer.desc.kv_cache_dtype
    )
    assert pool[2:] == page_per_token
    if core is CoreAttn.QSA:
        assert layer.indexer is not None
        meta_pool = torch.empty(
            (3, kernel_page, *page_per_token),
            dtype=layer.desc.kv_cache_dtype,
            device="meta",
        )
        idx_shape = index_pool_shape(layer.indexer, meta_pool)
        assert tokamax_qsa_page_geometry_ok(
            compress_ratio=layer.indexer.compress_ratio,
            main_pages=meta_pool.shape[0],
            page_size=meta_pool.shape[1],
            index_pages=idx_shape[0],
            index_blocks_per_page=2 * idx_shape[1],
            shared_index_tables=True,
        )
    assert (
        cache_config.mamba_page_size_padded // cache_config.block_size
        == bytes_per_token
    )


def _ple_window_bytes_fused() -> int:
    """Leading block bytes of one fused (tokamax) PLE state: an
    ``hc_hidden``-wide window of 32-bit words over 8 sublanes."""
    return _CKPT["hidden_size"] * _CKPT["hc_count"] * 8 * 4


def _ple_state_bytes_nibbles() -> int:
    """Bytes of one planar-nibble PLE state in an 8-bit pool: the
    ``((taps - 1) * dilation, hc_hidden)`` bf16 conv window and the
    ``ngram_size - 1`` int32 context ids, one byte per 4-bit nibble."""
    window = (_CKPT["ple_conv_kernel_size"] - 1) * _CKPT["ngram_size"]
    window_values = window * _CKPT["hidden_size"] * _CKPT["hc_count"]
    context_ids = _CKPT["ngram_size"] - 1
    return window_values * 16 // 4 + context_ids * 32 // 4


@pytest.mark.parametrize(
    (
        "tp",
        "ssm_dtype",
        "num_speculative_tokens",
        "max_model_len",
        "batched_rpa",
        "tokamax_qsa_op",
        "backend",
        "block_size",
        "kernel_page",
        "row_bytes",
    ),
    [
        # Folded Batched RPA on CUSTOM: blocks align to its 128/256-token pages.
        (
            2,
            "float32",
            0,
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            AttentionBackendEnum.CUSTOM,
            3200,
            128,
            512,
        ),
        (
            4,
            "float32",
            0,
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            AttentionBackendEnum.CUSTOM,
            1664,
            128,
            512,
        ),
        (
            8,
            "float32",
            0,
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            AttentionBackendEnum.CUSTOM,
            896,
            128,
            512,
        ),
        (
            2,
            "bfloat16",
            0,
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            AttentionBackendEnum.CUSTOM,
            1664,
            128,
            512,
        ),
        (
            4,
            "bfloat16",
            0,
            _DENSE_MAX_MODEL_LEN,
            True,
            False,
            AttentionBackendEnum.CUSTOM,
            896,
            128,
            512,
        ),
        # Folded sparse tokamax QSA on default FLASH_ATTN and on CUSTOM,
        # including MTP K=3 (widened GDN conv state).
        (8, "float32", 0, _SPARSE_MAX_MODEL_LEN, False, True, None, 800, 800, 512),
        (8, "float32", 3, _SPARSE_MAX_MODEL_LEN, False, True, None, 832, 832, 512),
        (4, "bfloat16", 0, _SPARSE_MAX_MODEL_LEN, False, True, None, 832, 832, 512),
        (
            8,
            "float32",
            3,
            _SPARSE_MAX_MODEL_LEN,
            False,
            True,
            AttentionBackendEnum.CUSTOM,
            896,
            128,
            512,
        ),
        # Unfolded RPA v3 on the default backend: the page is the block.
        (8, "float32", 0, _DENSE_MAX_MODEL_LEN, False, False, None, 400, 400, 1024),
        (4, "bfloat16", 0, _DENSE_MAX_MODEL_LEN, False, False, None, 416, 416, 1024),
    ],
)
def test_block_holds_the_checkpoint_ple_state(
    monkeypatch: pytest.MonkeyPatch,
    tp: int,
    ssm_dtype: str,
    num_speculative_tokens: int,
    max_model_len: int,
    batched_rpa: bool,
    tokamax_qsa_op: bool,
    backend: AttentionBackendEnum | None,
    block_size: int,
    kernel_page: int,
    row_bytes: int,
) -> None:
    layer, registry = _build_layer(
        monkeypatch,
        tp=tp,
        cache_dtype="fp8",
        max_model_len=max_model_len,
        batched_rpa=batched_rpa,
        backend=backend,
        tokamax_qsa=tokamax_qsa_op,
        tokamax_qsa_op=tokamax_qsa_op,
    )
    assert layer.kv_fold_active is (row_bytes == 512)
    cache_config, page = _derive_block(
        monkeypatch,
        layer,
        registry,
        tp=tp,
        cache_dtype="fp8",
        ssm_dtype=ssm_dtype,
        num_speculative_tokens=num_speculative_tokens,
    )
    assert page == kernel_page
    # The pooled SSM + conv rows at row_bytes per token set the block.
    assert cache_config.block_size == block_size
    assert cache_config.mamba_page_size_padded == block_size * row_bytes
    pool_shape = PallasAttentionBackend.get_kv_cache_shape(
        2, block_size, layer.attn.num_kv_heads, layer.attn.head_size, FP8
    )
    assert math.prod(pool_shape[2:]) == row_bytes

    # A PLE layer keeps one state per block, in whole leading rows. The fused
    # kernel needs its window in fewer rows than the block holds (the context
    # ids follow it); the planar-nibble layout needs the window and the ids.
    window_bytes = _ple_window_bytes_fused()
    assert window_bytes % row_bytes == 0
    assert window_bytes // row_bytes < block_size
    assert _ple_state_bytes_nibbles() <= block_size * row_bytes
