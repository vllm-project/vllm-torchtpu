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
"""Shared CPU helpers for batched RPA tests (tracing, configs, validation)."""

import functools
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core as jax_core

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)

NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
BQ_SZ = 16
BKV_SZ = 32


def patch_tpu_7x_info():
    """Context manager pinning `pltpu.get_tpu_info` to a TPU7x chip on CPU."""
    return patch.object(pltpu, "get_tpu_info", return_value=_TPU_7X_INFO)


def make_cfgs(
    num_seqs: int,
    *,
    causal: bool = True,
    max_mm_ranges: int = 0,
    mode: configs.RpaCase = configs.RpaCase.MIXED,
    sliding_window: int | None = None,
    cp_group_size: int | None = None,
    attention_scope: configs.AttentionScope = configs.AttentionScope.FULL,
    decode_query_size: int = 1,
    batch_size: int | None = None,
    bkv_sz: int = BKV_SZ,
    page_size: int = 16,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
) -> configs.RpaConfigs:
    return configs.RpaConfigs(
        block=configs.BlockSizes(
            bq_sz=BQ_SZ,
            bq_c_sz=BQ_SZ,
            bkv_sz=bkv_sz,
            batch_size=num_seqs if batch_size is None else batch_size,
        ),
        model=configs.ModelConfigs(
            num_q_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=128,
            mask_value=-1e9,
            sliding_window=sliding_window,
            causal=causal,
            max_mm_ranges=max_mm_ranges,
        ),
        serve=configs.ServingConfigs(
            num_seqs=num_seqs,
            page_size=page_size,
            total_q_tokens=num_seqs * BQ_SZ,
            num_page_indices=num_seqs * 32,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.bfloat16,
            dtype_out=jnp.float32,
            decode_query_size=decode_query_size,
            cp_group_size=cp_group_size,
            attention_scope=attention_scope,
            kv_layout=kv_layout,
        ),
        mode=mode,
        vmem_limit_bytes=64 * 1024 * 1024,
    )


def validate_inputs(cfgs: configs.RpaConfigs) -> None:
    """Runs `cfgs.validate_inputs` on minimal valid shapes with TPU7x info."""
    tokens, seqs = cfgs.block.bq_sz, cfgs.serve.num_seqs
    q = jnp.zeros((tokens, NUM_Q_HEADS, 128), jnp.bfloat16)
    k = jnp.zeros((tokens, NUM_KV_HEADS, 128), jnp.bfloat16)
    int32 = lambda n: jnp.zeros((n,), jnp.int32)  # noqa: E731
    with patch_tpu_7x_info():
        kv_cache = jnp.zeros(
            wrapper.get_kv_cache_shape(
                4,
                cfgs.serve.page_size,
                NUM_KV_HEADS,
                128,
                jnp.bfloat16,
                kv_layout=cfgs.serve.kv_layout,
            ),
            jnp.bfloat16,
        )
        cfgs.validate_inputs(
            q, k, k, kv_cache, int32(seqs), int32(2 * seqs), int32(seqs + 1), int32(3)
        )


def make_dummy_inputs(
    k_dtype=jnp.bfloat16,
    v_dtype=jnp.bfloat16,
    cache_dtype=jnp.bfloat16,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
) -> list[jax.ShapeDtypeStruct]:
    """Returns abstract input specs for `wrapper.ragged_paged_attention`."""
    tokens, kv_heads, head_dim, seqs = 16, 2, 128, 8
    cache_shape = wrapper.get_kv_cache_shape(
        16, 128, kv_heads, head_dim, cache_dtype, kv_layout=kv_layout
    )
    return [
        jax.ShapeDtypeStruct(shape, dtype)
        for shape, dtype in (
            ((tokens, 8, head_dim), jnp.bfloat16),
            ((tokens, kv_heads, head_dim), k_dtype),
            ((tokens, kv_heads, head_dim), v_dtype),
            (cache_shape, cache_dtype),
            ((seqs,), jnp.int32),
            ((2 * seqs,), jnp.int32),
            ((seqs + 1,), jnp.int32),
            ((3,), jnp.int32),
        )
    ]


def trace_ragged_paged_attention(
    k_dtype, v_dtype, cache_dtype, kv_layout: configs.KVLayout
) -> jax_core.ClosedJaxpr:
    """Returns the jaxpr of `wrapper.ragged_paged_attention` on a TPU7x for new
    K/V and a KV cache of the given dtypes. Its jit cache is cleared before and
    after, so no other trace of the same signature stands in for this one."""
    args = make_dummy_inputs(k_dtype, v_dtype, cache_dtype, kv_layout)
    trace = jax.make_jaxpr(
        functools.partial(wrapper.ragged_paged_attention, kv_layout=kv_layout)
    )
    wrapper.ragged_paged_attention.clear_cache()
    try:
        with patch_tpu_7x_info():
            return trace(*args)
    finally:
        wrapper.ragged_paged_attention.clear_cache()
