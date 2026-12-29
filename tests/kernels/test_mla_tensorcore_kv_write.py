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
"""TPU test of the TensorCore writer for the sparse-MLA FP8 caches.

After `write_kv` the caches must hold a direct quantize-and-store of this
step's latents at every cached position, with every other page untouched.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.mla import tensorcore_kv_write

pytestmark = pytest.mark.tpu_test

PAGE = 256
PAGES_PER_SEQ = 8
PAGES = 48
SLOTS = 8
# (kv_len, q_len): two decodes, then prefill chunks (one starts mid-page and
# mid-rope-tile, one is a whole first chunk).
REQUESTS = [(700, 1), (1801, 1), (1500, 300), (1290, 515), (5, 5)]
NUM_TOKENS = 1152


def _fp8_bytes(x):
    x8 = jnp.asarray(x, jnp.float32).astype(jnp.float8_e4m3fn)
    return np.asarray(jax.lax.bitcast_convert_type(x8, jnp.uint8))


def test_write_kv_matches_direct_store():
    rng = np.random.default_rng(0)
    seq_lens = np.zeros(SLOTS, np.int32)
    starts = np.zeros(SLOTS + 1, np.int32)
    for i, (kv, q) in enumerate(REQUESTS):
        seq_lens[i] = kv
        starts[i + 1] = starts[i] + q
    starts[len(REQUESTS) + 1 :] = starts[len(REQUESTS)]
    tables = np.zeros((SLOTS, PAGES_PER_SEQ), np.int32)
    perm = rng.permutation(PAGES - 1)
    for i in range(len(REQUESTS)):
        tables[i] = perm[i * PAGES_PER_SEQ : (i + 1) * PAGES_PER_SEQ]
    # Earlier positions hold arbitrary FP8 bytes; a rope row's padding is 0.
    nope = rng.integers(0, 256, (PAGES, PAGE, 512)).astype(np.uint8)
    rope = rng.integers(0, 256, (PAGES, PAGE, 128)).astype(np.uint8)
    rope[..., 64:] = 0
    kv_c = jnp.asarray(rng.standard_normal((NUM_TOKENS, 512)) * 2, jnp.bfloat16)
    k_pe = jnp.asarray(rng.standard_normal((NUM_TOKENS, 64)), jnp.bfloat16)

    write = jax.jit(tensorcore_kv_write.write_kv, donate_argnums=(0, 1))
    got_nope, got_rope = write(
        jnp.asarray(nope.reshape(PAGES, PAGE, 4, 128)),
        jnp.asarray(rope.reshape(PAGES, PAGE // 4, 4, 128)),
        kv_c,
        k_pe,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(starts),
        jnp.asarray([2, len(REQUESTS), len(REQUESTS)], jnp.int32),
    )

    # The expected caches: this step's (bf16-rounded) latents stored.
    want_nope, want_rope = nope.copy(), rope.copy()
    kv_c, k_pe = np.asarray(kv_c, np.float32), np.asarray(k_pe, np.float32)
    for i, (kv, q) in enumerate(REQUESTS):
        for j, pos in enumerate(range(kv - q, kv)):
            page, slot = tables[i, pos // PAGE], pos % PAGE
            want_nope[page, slot] = _fp8_bytes(kv_c[starts[i] + j])
            want_rope[page, slot, :64] = _fp8_bytes(k_pe[starts[i] + j])
    got_nope = np.asarray(got_nope).reshape(PAGES, PAGE, 512)
    got_rope = np.asarray(got_rope).reshape(PAGES, PAGE, 128)
    # Every cached position; slots past a request's length may change (the
    # kernel rewrites whole four-token rope tiles).
    for i, (kv, _) in enumerate(REQUESTS):
        pos = np.arange(kv)
        pages, slots = tables[i, pos // PAGE], pos % PAGE
        np.testing.assert_array_equal(got_nope[pages, slots], want_nope[pages, slots])
        np.testing.assert_array_equal(got_rope[pages, slots], want_rope[pages, slots])
    untouched = np.setdiff1d(np.arange(PAGES), tables[: len(REQUESTS)])
    np.testing.assert_array_equal(got_nope[untouched], nope[untouched])
    np.testing.assert_array_equal(got_rope[untouched], rope[untouched])


def test_write_kv_estimates_each_tokens_rows():
    i32 = jnp.int32
    got = kernel_cost_estimates(
        tensorcore_kv_write.write_kv,
        jnp.zeros((PAGES, PAGE, 4, 128), jnp.uint8),
        jnp.zeros((PAGES, PAGE // 4, 4, 128), jnp.uint8),
        jnp.zeros((NUM_TOKENS, 512), jnp.bfloat16),
        jnp.zeros((NUM_TOKENS, 64), jnp.bfloat16),
        jnp.zeros((SLOTS,), i32),
        jnp.zeros((SLOTS * PAGES_PER_SEQ,), i32),
        jnp.zeros((SLOTS + 1,), i32),
        jnp.zeros((3,), i32),
    )["mla_tensorcore_kv_write"]
    assert got["flops"] == 2 * NUM_TOKENS * (512 + 64)
    meta = 4 * (SLOTS + SLOTS * PAGES_PER_SEQ + SLOTS + 1 + 1)
    latents = 2 * NUM_TOKENS * (512 + 64)
    # 512 nope bytes and a quarter rope tile per token; a tile per request.
    writes = NUM_TOKENS * (512 + 128) + SLOTS * 512
    assert got["bytes_accessed"] == meta + latents + writes
