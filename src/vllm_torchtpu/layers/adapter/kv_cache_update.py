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
"""TorchTPU adapter helpers for standalone KV-only update & skip-KV attention."""

from __future__ import annotations

from typing import Any, cast

import jax
import torch
from torch.tpu import pallas
from vllm.model_executor.layers.attention.attention import get_attention_context

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kv_update import (
    pallas_kv_cache_update,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasMLAttentionBackendImpl,
    get_vllm_model_wrapper_context,
    is_pcp_streaming_attention_metadata,
    kv_page_head_padding,
    quantize_kv,
)
from vllm_torchtpu.utils import synchronize_tensors

_kv_update_op: Any = None


def _kv_cache_update_jax(
    kv_cache: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
) -> jax.Array:
    """Full signature required by `pallas.jax_op` `_verify_signature`."""
    page_indices = block_tables.reshape(-1)
    return pallas_kv_cache_update(
        kv_cache,
        key,
        value,
        seq_lens,
        page_indices,
        query_start_loc,
        request_distribution,
    )


def _get_kv_update_op() -> Any:
    """Return the cached Pallas KV-update custom op without context managers."""
    global _kv_update_op
    if _kv_update_op is not None:
        return _kv_update_op
    donate = None if envs.TPU_KERNEL_ITER_MODE else (0,)
    op = pallas.jax_op(
        "pallas::kv_cache_update_v3",
        _kv_cache_update_jax,
        donate_argnums=donate,
    )

    def _fake_kv_update(
        kv_cache: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> torch.Tensor:
        del (
            key,
            value,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        return torch.empty_like(kv_cache)

    op.register_fake(_fake_kv_update)
    _kv_update_op = op
    return op


def init_kv_update_op() -> None:
    """Eagerly register the Pallas KV-update custom op before torch.compile."""
    _get_kv_update_op()


def _build_skip_kv_rpa_kernel(
    impl: PallasAttentionBackendImpl, target_layer: Any
) -> Any:
    """Build a dedicated skip_kv_update=True RPA op without colliding in config_cache.

    `PallasAttentionBackendImpl._build_rpa_kernel`'s `config_key` omits
    `skip_kv_update`, so calling it after a layer's `skip_kv_update=False`
    warmup would return the KV-writing op and overwrite tip KV slots with
    zeros. Temporarily clearing `_kernel_config_cache` forces lookup into
    `_kernel_registry` (which keys on `skip_kv_update=True`).
    """
    k_scale = (
        getattr(target_layer, "_k_scale_float", 1.0)
        if impl.kv_cache_quantized_dtype
        else None
    )
    v_scale = (
        getattr(target_layer, "_v_scale_float", 1.0)
        if impl.kv_cache_quantized_dtype
        else None
    )
    saved_config_cache = dict(impl._kernel_config_cache)
    impl._kernel_config_cache.clear()
    try:
        return impl._build_rpa_kernel(
            None,
            k_scale,
            v_scale,
            skip_kv_update=True,
            use_pcp_streaming=False,
            cp_kv_cache_interleave_size=0,
            block_major=impl._bm_kernel,
        )
    finally:
        impl._kernel_config_cache.clear()
        impl._kernel_config_cache.update(saved_config_cache)


def init_s2b_layer_kernels(attn_layer: Any, *, layer: Any = None) -> None:
    """Pre-build S2b KV-update and skip-KV RPA ops outside torch.compile."""
    init_kv_update_op()
    target_layer = layer if layer is not None else attn_layer
    impl = cast(PallasAttentionBackendImpl, target_layer.impl)
    cast(Any, impl)._s2b_skip_kv_rpa_kernel = _build_skip_kv_rpa_kernel(
        impl, target_layer
    )


def supports_s2b_kv_update(attn_layer: Any) -> bool:
    """Return True when `attn_layer` uses a 5D HEAD_ALONG_SUBLANE RPAv3 cache."""
    impl = getattr(attn_layer, "impl", None)
    if impl is None or isinstance(impl, PallasMLAttentionBackendImpl):
        return False
    if not isinstance(impl, PallasAttentionBackendImpl):
        return False
    if impl.kv_layout is not batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE:
        return False
    if impl.dcp_world_size != 1 or impl.sinks is not None:
        return False
    if getattr(impl, "_bm_kernel", False) or getattr(impl, "_pcp_streaming", False):
        return False
    return getattr(impl, "_subpage_split", 1) == 1 and impl.sliding_window is None


def pallas_kv_cache_update_for_layer(
    attn_layer: Any,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    """Write `key` and `value` into `attn_layer`'s 5D KV cache via Pallas DMA."""
    attn_metadata, layer, kv_cache, _ = get_attention_context(attn_layer.layer_name)
    if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
        return
    impl = cast(PallasAttentionBackendImpl, layer.impl)
    ctx = get_vllm_model_wrapper_context()
    if ctx.kv_cache_bundle is not None or is_pcp_streaming_attention_metadata(
        attn_metadata
    ):
        raise RuntimeError(
            "pallas_kv_cache_update_for_layer does not support bundled or PCP caches."
        )
    if kv_cache.ndim != 5:
        raise RuntimeError(
            "pallas_kv_cache_update_for_layer requires 5D kv_cache, "
            f"got {tuple(kv_cache.shape)}."
        )

    num_tokens = key.shape[0]
    key = key.view(num_tokens, impl.num_kv_heads, impl.head_size)
    value = value.view(num_tokens, impl.num_kv_heads, impl.head_size)

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    native_page = PallasAttentionBackend.get_kv_cache_shape(
        1, 1, impl.num_kv_heads, impl.head_size, kv_cache.dtype
    )[2:]
    pad_size = kv_page_head_padding(
        tuple(kv_cache.shape[-3:]), native_page, kv_cache.shape[-1], impl.head_size
    )
    if pad_size:
        key = torch.nn.functional.pad(key, (0, pad_size))
        value = torch.nn.functional.pad(value, (0, pad_size))

    if impl.kv_cache_quantized_dtype is not None:
        k_scale = layer._k_scale_float
        v_scale = layer._v_scale_float
        if k_scale == 0.0 or v_scale == 0.0:
            raise ValueError("k_scale_float and v_scale_float must be non-zero")
        key, quantized_value = quantize_kv(
            impl.kv_cache_quantized_dtype, key, value, k_scale, v_scale
        )
        assert quantized_value is not None
        value = quantized_value

    block_tables = cast(torch.Tensor, attn_metadata.block_tables)
    new_kv_cache = _get_kv_update_op()(
        kv_cache,
        key,
        value,
        attn_metadata.seq_lens,
        block_tables,
        attn_metadata.query_start_loc,
        attn_metadata.request_distribution,
    )
    kv_cache.copy_(new_kv_cache)
    if not torch.compiler.is_compiling():
        synchronize_tensors(kv_cache, wait=False)


def attention_skip_kv_update_for_layer(
    attn_layer: Any,
    query: torch.Tensor,
) -> torch.Tensor:
    """Run RPAv3 read-only attention (`skip_kv_update=True`) on `attn_layer`."""
    attn_metadata, layer, kv_cache, _ = get_attention_context(attn_layer.layer_name)
    query_dim = query.dim()
    q_len = query.shape[0]
    impl = cast(PallasAttentionBackendImpl, layer.impl)
    if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
        return torch.ones_like(query)

    query = query.view(q_len, impl.num_heads, impl.head_size)
    key = query.new_zeros((q_len, impl.num_kv_heads, impl.head_size))
    value = key

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    if kv_cache.ndim == 4:
        pool_head_dim = impl.head_size
    elif impl._pool_is_seq_along_lane:
        pool_head_dim = kv_cache.shape[-3] * kv_cache.shape[-2]
    else:
        pool_head_dim = kv_cache.shape[-1]
    native_page = PallasAttentionBackend.get_kv_cache_shape(
        1, 1, impl.num_kv_heads, impl.head_size, kv_cache.dtype
    )[2:]
    pad_size = kv_page_head_padding(
        tuple(kv_cache.shape[-3:]), native_page, pool_head_dim, impl.head_size
    )
    if pad_size:
        query = torch.nn.functional.pad(query, (0, pad_size))
        key = torch.nn.functional.pad(key, (0, pad_size))
        value = torch.nn.functional.pad(value, (0, pad_size))

    if impl.kv_cache_quantized_dtype is not None:
        k_scale = layer._k_scale_float
        v_scale = layer._v_scale_float
        if k_scale == 0.0 or v_scale == 0.0:
            raise ValueError("k_scale_float and v_scale_float must be non-zero")
        key, quantized_value = quantize_kv(
            impl.kv_cache_quantized_dtype, key, value, k_scale, v_scale
        )
        assert quantized_value is not None
        value = quantized_value

    rpa_kernel = getattr(impl, "_s2b_skip_kv_rpa_kernel", None)
    if rpa_kernel is None:
        if torch.compiler.is_compiling():
            raise RuntimeError(
                "S2b skip-KV RPA kernel was not initialized before torch.compile; "
                "call init_s2b_layer_kernels() first."
            )
        rpa_kernel = _build_skip_kv_rpa_kernel(impl, layer)
        cast(Any, impl)._s2b_skip_kv_rpa_kernel = rpa_kernel
    outputs = rpa_kernel(
        kv_cache,
        query,
        key,
        value,
        attn_metadata.seq_lens,
        cast(torch.Tensor, attn_metadata.block_tables),
        attn_metadata.query_start_loc,
        attn_metadata.request_distribution,
        impl.sinks,
    )
    if outputs.shape[-1] > impl.head_size:
        outputs = outputs[..., : impl.head_size]
    if query_dim == 2:
        outputs = outputs.reshape(q_len, impl.num_heads * impl.head_size)
    return outputs
