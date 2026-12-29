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
"""Traces the batched RPA kernel's wrapper on CPU, for tests of its inputs."""

import functools
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core as jax_core

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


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
        with patch.object(pltpu, "get_tpu_info", return_value=_TPU_7X_INFO):
            return trace(*args)
    finally:
        wrapper.ragged_paged_attention.clear_cache()
