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
"""The decode block that decode_window selects, traced on CPU."""

import functools
from unittest import mock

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


def _inputs():
    num_q_heads, num_kv_heads, head_dim = 16, 1, 256
    max_seqs, pages_per_seq, page_size = 8, 1024, 128
    tokens = 4 * max_seqs
    layout = configs.KVLayout.SEQ_ALONG_LANE
    q = jnp.zeros((tokens, num_q_heads, head_dim), jnp.bfloat16)
    k = jnp.zeros((tokens, num_kv_heads, head_dim), jnp.float8_e4m3fn)
    kv_shape = wrapper.get_kv_cache_shape(
        16,
        page_size,
        num_kv_heads,
        head_dim,
        jnp.float8_e4m3fn,
        kv_layout=layout,
        chip_version=pltpu.ChipVersion.TPU_7X,
    )
    return (
        q,
        k,
        k,
        jnp.zeros(kv_shape, jnp.float8_e4m3fn),
        jnp.ones((max_seqs,), jnp.int32),
        jnp.zeros((max_seqs * pages_per_seq,), jnp.int32),
        jnp.arange(max_seqs + 1, dtype=jnp.int32),
        jnp.array([max_seqs] * 3, jnp.int32),
    )


def _decode_blocks(**kwargs):
    """The DECODE block the kernel gets, and the default decode block of each
    decode_query_size the wrapper asked calculate_block_sizes for."""
    blocks, defaults = [], {}
    rpa_kernel, calculate = kernel.rpa_kernel, wrapper.calculate_block_sizes

    def kernel_spy(*args, cfgs, **kw):
        if cfgs.mode == configs.RpaCase.DECODE:
            blocks.append(cfgs.block)
        return rpa_kernel(*args, cfgs=cfgs, **kw)

    def calculate_spy(*args, decode_query_size=1, **kw):
        result = calculate(*args, decode_query_size=decode_query_size, **kw)
        defaults[decode_query_size] = result[0]
        return result

    # The spies run while the jitted wrapper traces: drop cached traces.
    jax.clear_caches()
    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=_TPU_7X_INFO),
        mock.patch.object(kernel, "rpa_kernel", kernel_spy),
        mock.patch.object(wrapper, "calculate_block_sizes", calculate_spy),
    ):
        jax.make_jaxpr(
            functools.partial(
                wrapper.ragged_paged_attention,
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                **kwargs,
            )
        )(*_inputs())
    (block,) = blocks
    return block, defaults


def test_default_decode_block_without_decode_window():
    block, defaults = _decode_blocks(decode_query_size=4)
    assert block == defaults[4]


def test_decode_window_computes_the_window_in_one_chunk():
    block, defaults = _decode_blocks(decode_query_size=4, decode_window=4)
    default = defaults[4]
    assert block == configs.BlockSizes(4, 4, default.bkv_sz, default.batch_size)


def test_one_query_decode_takes_the_kv_block_of_the_window():
    block, defaults = _decode_blocks(decode_window=4)
    window = defaults[4]
    assert block == configs.BlockSizes(1, 1, window.bkv_sz, window.batch_size)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(decode_query_size=4, decode_window=2),
        dict(decode_window=4, decode_block_sizes=configs.BlockSizes(1, 1, 256, 8)),
    ],
)
def test_invalid_decode_window_refuses(kwargs):
    with pytest.raises(ValueError, match="decode_window"):
        _decode_blocks(**kwargs)
