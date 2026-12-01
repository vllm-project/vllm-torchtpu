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
"""TPU tests for the folded (lane-slot) fp8 HEAD_ALONG_SUBLANE KV cache.

Runs decode and mixed batches with `fold_kv_head_dim` on and off and checks the
output against a float32 reference and the written-back cache against the
expected K/V, so both the new-KV packing in `prepare_inputs` and the folded K/V
load in the kernel are exercised.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa import tpu_test_utils as tu
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

pytestmark = [
    pytest.mark.tpu_test,
    pytest.mark.skipif(not tu.on_tpu(), reason="requires a TPU"),
]

_HEAD_DIM = 256
_PAGE_SIZE = 16
_KV_DTYPE = jnp.float8_e4m3fn
_Q_DTYPE = jnp.bfloat16
_TOL = 5e-2


def _run(batch, cache, keys, values, distribution, fold, blocks):
    out, new_cache = wrapper.ragged_paged_attention(
        *batch.args(cache, keys, values, distribution),
        sm_scale=_HEAD_DIM**-0.5,
        kv_layout=tu.HAS,
        decode_block_sizes=blocks[0],
        prefill_block_sizes=blocks[1],
        fold_kv_head_dim=fold,
    )
    out, new_cache = jax.block_until_ready((out, new_cache))
    return np.asarray(out.astype(jnp.float32)), new_cache


_EXPLICIT = (
    configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=256, batch_size=2),
    configs.BlockSizes(bq_sz=64, bq_c_sz=32, bkv_sz=256, batch_size=2),
)
_AUTO = (None, None)


@pytest.mark.parametrize("blocks", [_EXPLICIT, _AUTO], ids=["explicit", "auto"])
@pytest.mark.parametrize("mode", ["decode", "mixed"])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_folded_fp8_cache_matches_reference_and_unfolded(num_kv_heads, mode, blocks):
    rng = np.random.default_rng(10 + num_kv_heads)
    if mode == "decode":
        kv_lens = (37, 300, 129, 1)
        q_lens = (1,) * len(kv_lens)
    else:
        kv_lens = (37, 300, 129, 80, 513)
        q_lens = (1, 17, 64, 80, 33)
    batch = tu.Batch(
        rng,
        q_lens,
        kv_lens,
        num_q_heads=12 * num_kv_heads,
        num_kv_heads=num_kv_heads,
        head_dim=_HEAD_DIM,
        page_size=_PAGE_SIZE,
        q_dtype=_Q_DTYPE,
        kv_dtype=_KV_DTYPE,
    )
    n = batch.num_seqs
    distribution = (n, n, n) if mode == "decode" else (0, 0, n)
    keys, values = batch.new_kv()
    cached = batch.logical_cache(include_new=False)
    expected_cache = batch.logical_cache(include_new=True)
    ref = batch.reference(_HEAD_DIM**-0.5)

    outs = {}
    for fold in (False, True):
        cache = batch.cache_array(cached, tu.HAS)
        if fold:
            cache = wrapper.fold_kv_cache_head_dim(cache, num_kv_heads, _HEAD_DIM)
            # One fp8 KV head: (..., 1, 4, 128), 512 B per token.
            assert cache.shape[2:] == (num_kv_heads, 4, 128)
            bytes_per_token = math.prod(cache.shape[2:]) * cache.dtype.itemsize
            assert bytes_per_token == 2 * num_kv_heads * _HEAD_DIM
        out, new_cache = _run(batch, cache, keys, values, distribution, fold, blocks)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out, ref, atol=_TOL, rtol=_TOL)
        if fold:
            new_cache = wrapper.unfold_kv_cache_head_dim(
                new_cache, num_kv_heads, _HEAD_DIM
            )
        got_cache = batch.logical_from_array(new_cache, tu.HAS)
        live = batch.live_mask()
        np.testing.assert_array_equal(got_cache[live], expected_cache[live])
        outs[fold] = out

    np.testing.assert_allclose(outs[True], outs[False], atol=1e-2, rtol=1e-2)
