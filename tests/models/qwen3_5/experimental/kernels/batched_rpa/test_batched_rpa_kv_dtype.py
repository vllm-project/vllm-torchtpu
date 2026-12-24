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
"""The batched RPA copy's check of the new K/V against the KV cache's dtype,
traced on CPU."""

import functools
import itertools
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa import (
    configs,
    kernel,
    wrapper,
)

_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)

# The caches the attention layer allocates for this kernel: bf16, and fp8 for
# --kv-cache-dtype fp8 / fp8_e4m3 (e4m3) and fp8_e5m2.
_CACHE_DTYPES = [jnp.bfloat16, jnp.float8_e4m3fn, jnp.float8_e5m2]


def _dtype_id(dtype) -> str:
    return jnp.dtype(dtype).name


def _trace(k_dtype, v_dtype, cache_dtype, kv_layout: configs.KVLayout):
    """Traces `wrapper.ragged_paged_attention` on a TPU7x for new K/V and a KV
    cache of the given dtypes. Its jit cache is cleared before and after, so
    no other trace of the same signature stands in for this one."""
    tokens, kv_heads, head_dim, seqs = 16, 2, 128, 8
    cache_shape = wrapper.get_kv_cache_shape(
        16, 128, kv_heads, head_dim, cache_dtype, kv_layout=kv_layout
    )
    args = [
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
    trace = jax.make_jaxpr(
        functools.partial(wrapper.ragged_paged_attention, kv_layout=kv_layout)
    )
    wrapper.ragged_paged_attention.clear_cache()
    try:
        with patch.object(pltpu, "get_tpu_info", return_value=_TPU_7X_INFO):
            return trace(*args)
    finally:
        wrapper.ragged_paged_attention.clear_cache()


@pytest.fixture
def kernel_calls():
    """Counts the wrapper's kernel calls."""
    with patch.object(kernel, "rpa_kernel", wraps=kernel.rpa_kernel) as calls:
        yield calls


@pytest.mark.parametrize("dtype", _CACHE_DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("kv_layout", list(configs.KVLayout))
def test_kv_in_the_cache_dtype_traces(kv_layout, dtype, kernel_calls):
    _trace(dtype, dtype, dtype, kv_layout)
    assert kernel_calls.call_count > 0


@pytest.mark.parametrize(
    "kv_dtype,cache_dtype",
    list(itertools.permutations(_CACHE_DTYPES, 2)),
    ids=_dtype_id,
)
@pytest.mark.parametrize("kv_layout", list(configs.KVLayout))
def test_kv_not_in_the_cache_dtype_is_refused_before_the_kernel(
    kv_layout, kv_dtype, cache_dtype, kernel_calls
):
    """The kernel copies new K/V into the cache without a cast; Mosaic would
    refuse the copy only when lowering for the TPU, with a DMA error."""
    with pytest.raises(ValueError) as error:
        _trace(kv_dtype, kv_dtype, cache_dtype, kv_layout)
    assert kernel_calls.call_count == 0
    kv, cache = _dtype_id(kv_dtype), _dtype_id(cache_dtype)
    message = str(error.value)
    assert message.startswith("Batched RPA kernel:"), message
    assert f"keys ({kv}) and values ({kv})" in message, message
    assert f"the KV cache's dtype ({cache})" in message, message


@pytest.mark.parametrize("other", [jnp.float8_e4m3fn, jnp.float32], ids=_dtype_id)
@pytest.mark.parametrize("mismatched", ["keys", "values"])
def test_keys_or_values_alone_not_in_the_cache_dtype_are_refused(
    mismatched, other, kernel_calls
):
    # Checked before prepare_inputs concatenates them, where JAX would refuse
    # fp8 next to bf16 with a type promotion error of its own.
    bf16 = jnp.bfloat16
    k_dtype, v_dtype = (other, bf16) if mismatched == "keys" else (bf16, other)
    with pytest.raises(ValueError, match=rf"{mismatched} \({_dtype_id(other)}\)"):
        _trace(k_dtype, v_dtype, bf16, configs.KVLayout.SEQ_ALONG_LANE)
    assert kernel_calls.call_count == 0
