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
"""RPA v3 attention sinks and sliding windows: the kernel against its
reference on TPU.

A sink is one extra logit per q head with a zero value row (gpt-oss, MiMo-V2).
The reference concatenates it to every softmax row; the kernel starts each
query block's online softmax at it. With a sliding window the kernel skips KV
blocks before each query block's window, but must still write every new token
to the cache.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    get_kv_cache_shape,
    ragged_paged_attention,
    ref_ragged_paged_attention,
)

pytestmark = pytest.mark.tpu_test

# Decode, then a chunked prefill with cached context, then a fresh prefill.
_Q_LENS = (1, 1, 37, 70)
_KV_LENS = (300, 9, 160, 70)
_DISTRIBUTION = (2, 2, 4)
_PAGE = 16


def _inputs(num_q_heads, num_kv_heads, head_dim, seed):
    rng = np.random.default_rng(seed)
    tokens = sum(_Q_LENS)
    pages_per_seq = -(-max(_KV_LENS) // _PAGE)
    num_pages = len(_Q_LENS) * pages_per_seq
    shape = get_kv_cache_shape(num_pages, _PAGE, num_kv_heads, head_dim, jnp.bfloat16)
    pages = rng.permutation(num_pages).astype(np.int32)

    def normal(*shape):
        return jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)

    return (
        normal(tokens, num_q_heads, head_dim),
        normal(tokens, num_kv_heads, head_dim),
        normal(tokens, num_kv_heads, head_dim),
        normal(*shape),
        jnp.asarray(_KV_LENS, jnp.int32),
        jnp.asarray(pages),
        jnp.asarray(np.cumsum((0, *_Q_LENS)), jnp.int32),
        jnp.asarray(_DISTRIBUTION, jnp.int32),
        jnp.asarray(rng.standard_normal(num_q_heads) * 2, jnp.float32),
    )


@pytest.mark.parametrize("sliding_window", [None, 128])
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "head_dim"),
    [(8, 1, 192), (8, 2, 128), (6, 2, 128)],
    ids=["mimo_v2_tp8", "gqa4", "odd_heads_per_kv"],
)
def test_rpa_v3_sinks_match_reference(
    num_q_heads, num_kv_heads, head_dim, sliding_window
):
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    args = _inputs(num_q_heads, num_kv_heads, head_dim, seed=head_dim)
    kwargs = dict(sm_scale=head_dim**-0.5, sliding_window=sliding_window)
    got, got_cache = jax.jit(lambda *a: ragged_paged_attention(*a, **kwargs))(*args)
    want, want_cache = ref_ragged_paged_attention(*args, **kwargs)
    without_sink, _ = ref_ragged_paged_attention(*args[:-1], **kwargs)

    tokens = sum(_Q_LENS)
    got, want = (np.asarray(x[:tokens], np.float32) for x in (got, want))
    np.testing.assert_allclose(got, want, atol=2e-2, rtol=2e-2)
    np.testing.assert_array_equal(np.asarray(got_cache), np.asarray(want_cache))
    # The sinks matter at this scale, so the comparison above can see them.
    assert np.abs(want - np.asarray(without_sink[:tokens], np.float32)).max() > 0.1


@pytest.mark.parametrize("default_blocks", [True, False], ids=["default", "small"])
def test_rpa_v3_window_writes_every_new_token(default_blocks):
    """A prefill longer than one query block: the cache holds every new token,
    including those before the last query block's window, which a later
    request sharing the prefix reads."""
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    rng = np.random.default_rng(1)
    num_q_heads, num_kv_heads, head_dim, window = 8, 1, 192, 128
    q_lens, kv_lens = (1, 900), (700, 1000)
    tokens = sum(q_lens)
    pages_per_seq = -(-max(kv_lens) // _PAGE)
    num_pages = len(q_lens) * pages_per_seq
    shape = get_kv_cache_shape(num_pages, _PAGE, num_kv_heads, head_dim, jnp.bfloat16)

    def normal(*shape):
        return jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)

    args = (
        normal(tokens, num_q_heads, head_dim),
        normal(tokens, num_kv_heads, head_dim),
        normal(tokens, num_kv_heads, head_dim),
        normal(*shape),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(rng.permutation(num_pages).astype(np.int32)),
        jnp.asarray(np.cumsum((0, *q_lens)), jnp.int32),
        jnp.asarray((1, 1, 2), jnp.int32),
        jnp.asarray(rng.standard_normal(num_q_heads), jnp.float32),
    )
    kwargs = dict(sm_scale=head_dim**-0.5, sliding_window=window)
    blocks = {} if default_blocks else dict(m_block_sizes=(64, 32, 32, 16))
    got, got_cache = jax.jit(lambda *a: ragged_paged_attention(*a, **kwargs, **blocks))(
        *args
    )
    want, want_cache = ref_ragged_paged_attention(*args, **kwargs)
    np.testing.assert_array_equal(np.asarray(got_cache), np.asarray(want_cache))
    np.testing.assert_allclose(
        np.asarray(got[:tokens], np.float32),
        np.asarray(want[:tokens], np.float32),
        atol=2e-2,
        rtol=2e-2,
    )


def _edge_kv_lens(num_seqs, page, window):
    """KV lengths at and around page and window edges."""
    edges = (1, 2, page - 1, page, page + 1, window - 1, window, window + 1)
    edges += (window + page - 1, window + page, window + page + 1, 2 * window + 3)
    return tuple(edges[i % len(edges)] for i in range(num_seqs))


@pytest.mark.parametrize(
    ("q_lens", "kv_lens", "distribution", "kwargs"),
    [
        # Decode, a fixed-length PREFILL stage, then mixed, in one call.
        (
            (1, 1, 64, 64, 37),
            (500, 130, 64, 700, 37),
            (2, 4, 5),
            {"chunk_prefill_size": 64},
        ),
        # A ragged decode batch: the sliding-window decode stage takes its
        # sequences in groups (the last one partial) with default blocks, and
        # one at a time with small ones.
        ((1,) * 20, _edge_kv_lens(20, _PAGE, 128), (20, 20, 20), {}),
        (
            (1,) * 20,
            _edge_kv_lens(20, _PAGE, 128),
            (20, 20, 20),
            {"d_block_sizes": (1, 32, 1, 16)},
        ),
    ],
    ids=["prefill_stage", "ragged_decode", "ragged_decode_small_blocks"],
)
@pytest.mark.parametrize("sliding_window", [None, 128])
def test_rpa_v3_stages_in_one_call_match_reference(
    q_lens, kv_lens, distribution, kwargs, sliding_window
):
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    rng = np.random.default_rng(len(q_lens))
    num_q_heads, num_kv_heads, head_dim = 8, 2, 128
    tokens = sum(q_lens)
    pages_per_seq = -(-max(kv_lens) // _PAGE)
    num_pages = len(q_lens) * pages_per_seq
    shape = get_kv_cache_shape(num_pages, _PAGE, num_kv_heads, head_dim, jnp.bfloat16)

    def normal(*shape):
        return jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)

    args = (
        normal(tokens, num_q_heads, head_dim),
        normal(tokens, num_kv_heads, head_dim),
        normal(tokens, num_kv_heads, head_dim),
        normal(*shape),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(rng.permutation(num_pages).astype(np.int32)),
        jnp.asarray(np.cumsum((0, *q_lens)), jnp.int32),
        jnp.asarray(distribution, jnp.int32),
        jnp.asarray(rng.standard_normal(num_q_heads) * 2, jnp.float32),
    )
    ref_kwargs = dict(sm_scale=head_dim**-0.5, sliding_window=sliding_window)
    got, got_cache = jax.jit(
        lambda *a: ragged_paged_attention(*a, **ref_kwargs, **kwargs)
    )(*args)
    want, want_cache = ref_ragged_paged_attention(*args, **ref_kwargs)
    np.testing.assert_array_equal(np.asarray(got_cache), np.asarray(want_cache))
    np.testing.assert_allclose(
        np.asarray(got[:tokens], np.float32),
        np.asarray(want[:tokens], np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
