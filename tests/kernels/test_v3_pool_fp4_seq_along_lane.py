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
"""The pooled GDN V3 kernel on a unified pool of per-token FP4 KV pages.

`--kv-cache-dtype fp4_per_token_head` allocates SEQ_ALONG_LANE (HND) uint8
pages whose token row (320 B for one KV head of head_dim 256) is narrower than
a 512 B granule. The GDN state is sized in granule-aligned runs of tokens
(`gdn_pool_layout.granule_aligned_tokens`); these tests run the pooled kernel
on such a pool and compare it with the dense kernel on the same states.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kernels.gdn.v3.gdn_pool_state_utils import (
    GRANULE,
    read_states,
    recurrent_granules,
    write_states,
)

from vllm_torchtpu.gdn_pool_layout import derive_pooled_gdn_state_layout
from vllm_torchtpu.kernels.gdn.v3 import wrapper

pytestmark = pytest.mark.tpu_test

N_KQ, N_V, D_K, D_V = 2, 8, 128, 128
KERNEL_SIZE = 4
DIM = N_KQ * D_K * 2 + N_V * D_V  # 1536
KBS = 256  # kernel block (page) size in tokens
NUM_MGR = 5  # null block + 4 slots
_STATE_SHAPES = dict(recurrent_shape=(N_V, D_K, D_V), conv_shape=(KERNEL_SIZE - 1, DIM))


def _fp4_page() -> tuple[int, ...]:
    """Trailing axes of one per-token FP4 page: 1 KV head, head_dim 256."""
    from vllm_torchtpu.layers.adapter.attention import _per_token_fp4_kv_cache_shape

    return tuple(_per_token_fp4_kv_cache_shape(1, KBS, 1, 256, jnp.bfloat16)[1:])


PAGE = _fp4_page()
TOKEN_BYTES = math.prod(PAGE) // KBS
# Kernel blocks per manager block, as the platform sizes the unified pool.
LAYOUT = derive_pooled_gdn_state_layout(
    ssm_bytes=math.prod(_STATE_SHAPES["recurrent_shape"]) * 4,
    conv_bytes=math.prod(_STATE_SHAPES["conv_shape"]) * 4,
    token_bytes=TOKEN_BYTES,
)
SPLIT = -(-LAYOUT.required_tokens // KBS)


def test_fp4_page_is_narrower_than_a_granule():
    assert PAGE[-1] == KBS
    assert TOKEN_BYTES == 320
    assert TOKEN_BYTES % GRANULE != 0
    # Every manager block is still whole granules and holds the live state.
    block_bytes = SPLIT * KBS * TOKEN_BYTES
    assert block_bytes % GRANULE == 0
    live_granules = recurrent_granules(_STATE_SHAPES["recurrent_shape"]) + (
        math.prod(_STATE_SHAPES["conv_shape"]) * 4 // GRANULE
    )
    assert live_granules * GRANULE <= block_bytes


def _garbage_pool(seed: int) -> jax.Array:
    rng = np.random.default_rng(seed)
    shape = (NUM_MGR * SPLIT, *PAGE)
    return jnp.asarray(rng.integers(0, 256, size=shape, dtype=np.uint8))


def _rand_inputs(seed, num_tokens):
    rngs = iter(jax.random.split(jax.random.key(seed), 8))
    return dict(
        qkv=jax.random.normal(next(rngs), (num_tokens, DIM)),
        b=jax.random.normal(next(rngs), (num_tokens, N_V)),
        a=jax.random.normal(next(rngs), (num_tokens, N_V)),
        conv_weight=jax.random.normal(next(rngs), (DIM, 1, KERNEL_SIZE)),
        conv_bias=jax.random.normal(next(rngs), (DIM,)),
        a_log=jax.random.normal(next(rngs), (N_V,)),
        dt_bias=jax.random.normal(next(rngs), (N_V,)),
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
    )


def _read(pool, idx):
    return read_states(pool, idx, split=SPLIT, **_STATE_SHAPES)


def _run_dense(pool, idx, kwargs):
    """Reference: gather the states, run the dense kernel, scatter them back."""
    ssm, conv = _read(pool, idx)
    identity = jnp.arange(idx.shape[0], dtype=jnp.int32)
    (new_conv, new_ssm), out = wrapper.fused_conv1d_gdn(
        states=(conv, ssm), state_indices=identity, **kwargs
    )
    return write_states(pool, new_ssm, new_conv, idx, split=SPLIT), out


def _run_pooled(pool, idx, kwargs):
    """The pooled kernel on the pool, merged into manager blocks the way
    `gdn_attention._as_logical_block_pool` folds a SEQ_ALONG_LANE pool."""
    merged = pool.reshape(
        pool.shape[0] // SPLIT, SPLIT * pool.shape[1], *pool.shape[2:]
    )
    out_pool, out = wrapper.fused_conv1d_gdn(
        states=merged,
        state_indices=idx,
        conv_dtype=jnp.float32,
        recurrent_dtype=jnp.float32,
        **kwargs,
    )
    return out_pool.reshape(pool.shape), out


def _seed_states(pool, idx, seed):
    keys = iter(jax.random.split(jax.random.key(seed), 2))
    n = idx.shape[0]
    return write_states(
        pool,
        jax.random.normal(next(keys), (n, N_V, D_K, D_V)),
        jax.random.normal(next(keys), (n, KERNEL_SIZE - 1, DIM)),
        idx,
        split=SPLIT,
    )


def _compare(pool, idx, kwargs):
    pool_ref, out_ref = _run_dense(jnp.copy(pool), idx, kwargs)
    pool_out, out = _run_pooled(jnp.copy(pool), idx, kwargs)

    tol = dict(rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(np.asarray(out), np.asarray(out_ref), **tol)
    ssm_ref, conv_ref = _read(pool_ref, idx)
    ssm_out, conv_out = _read(pool_out, idx)
    np.testing.assert_allclose(np.asarray(ssm_out), np.asarray(ssm_ref), **tol)
    np.testing.assert_allclose(
        np.asarray(conv_out), np.asarray(conv_ref), rtol=2e-2, atol=2e-2
    )
    # Manager blocks no state lives in (the attention pages of the pool) must
    # come back byte-identical.
    touched = {int(m) for m in np.asarray(idx)}
    blocks = np.asarray(pool_out).reshape(NUM_MGR, -1)
    before = np.asarray(pool).reshape(NUM_MGR, -1)
    for mgr in range(NUM_MGR):
        if mgr not in touched:
            np.testing.assert_array_equal(blocks[mgr], before[mgr], err_msg=str(mgr))


def test_decode_continuation():
    n = 4
    idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    pool = _seed_states(_garbage_pool(0), idx, seed=10)
    kwargs = _rand_inputs(1, n) | dict(
        query_start_loc=jnp.arange(n + 1),
        distribution=jnp.array([n, n, n], dtype=jnp.int32),
        seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
    )
    _compare(pool, idx, kwargs)


def test_fresh_prefill_on_garbage_pool():
    idx = jnp.array([2, 4], dtype=jnp.int32)
    kwargs = _rand_inputs(2, 128) | dict(
        query_start_loc=jnp.array([0, 64, 128]),
        distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
        seq_lens=jnp.array([64, 64], dtype=jnp.int32),
    )
    _compare(_garbage_pool(3), idx, kwargs)


def test_mixed_decode_and_chunked_prefill():
    idx = jnp.array([1, 2, 3], dtype=jnp.int32)
    pool = _seed_states(_garbage_pool(6), idx, seed=12)
    kwargs = _rand_inputs(7, 130) | dict(
        query_start_loc=jnp.array([0, 1, 2, 130]),
        distribution=jnp.array([2, 2, 3], dtype=jnp.int32),
        seq_lens=jnp.array([9, 9, 160], dtype=jnp.int32),
    )
    _compare(pool, idx, kwargs)
