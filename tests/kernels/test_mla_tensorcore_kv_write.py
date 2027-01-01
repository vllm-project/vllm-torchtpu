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
"""Tests of the TensorCore writer for the sparse-MLA FP8 caches.

After `write_kv` the caches must hold a direct quantize-and-store of this
step's latents at every cached position, with every other page untouched
(a TPU test). The estimate, VMEM-limit and input checks trace for a v6e on
any host.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_mesh
from vllm_torchtpu.kernels.mla import tensorcore_kv_write

PAGE = 256
PAGES_PER_SEQ = 8
PAGES = 48
SLOTS = 8
# (kv_len, q_len): two decodes, then prefill chunks (one starts mid-page and
# mid-rope-tile, one is a whole first chunk).
REQUESTS = [(700, 1), (1801, 1), (1500, 300), (1290, 515), (5, 5)]
NUM_TOKENS = 1152


def _fp8_bytes(x, k_scale=1.0):
    fp8_max = tensorcore_kv_write.FP8_MAX
    x = np.clip(np.asarray(x, np.float32) / k_scale, -fp8_max, fp8_max)
    x8 = jnp.asarray(x).astype(jnp.float8_e4m3fn)
    return np.asarray(jax.lax.bitcast_convert_type(x8, jnp.uint8))


@pytest.mark.tpu_test
@pytest.mark.parametrize("k_scale", [1.0, 0.5])
def test_write_kv_matches_direct_store(k_scale):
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
    kv_c = rng.standard_normal((NUM_TOKENS, 512)) * 2
    k_pe = rng.standard_normal((NUM_TOKENS, 64))
    # A few latents past the FP8 range at this scale, which the clamp holds.
    kv_c[::97, ::61] = 600 * k_scale
    k_pe[::89, ::17] = -900 * k_scale
    kv_c, k_pe = jnp.asarray(kv_c, jnp.bfloat16), jnp.asarray(k_pe, jnp.bfloat16)

    # The scale is static: the kernel closes over it.
    write = jax.jit(
        functools.partial(tensorcore_kv_write.write_kv, k_scale=k_scale),
        donate_argnums=(0, 1),
    )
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
            want_nope[page, slot] = _fp8_bytes(kv_c[starts[i] + j], k_scale)
            want_rope[page, slot, :64] = _fp8_bytes(k_pe[starts[i] + j], k_scale)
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
    # Traced for a v6e, on any host.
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
        mesh=v6e_mesh(),
    )["mla_tensorcore_kv_write"]
    assert got["flops"] == 2 * NUM_TOKENS * (512 + 64)
    meta = 4 * (SLOTS + SLOTS * PAGES_PER_SEQ + SLOTS + 1 + 1)
    latents = 2 * NUM_TOKENS * (512 + 64)
    # 512 nope bytes and a quarter rope tile per token; a tile per request.
    writes = NUM_TOKENS * (512 + 128) + SLOTS * 512
    assert got["bytes_accessed"] == meta + latents + writes


def test_write_kv_fits_a_2048_token_step_and_refuses_larger():
    """A 2,048-token step on 8 slots fits half of a v7x's 64 MiB; a
    16,384-token step on 64 slots needs about 95 MiB and raises, traced for a
    v6e (a 64 MiB limit) on any host."""
    assert tensorcore_kv_write.kv_write_vmem_bytes(2048, 8, PAGE) < 32 * 2**20
    assert tensorcore_kv_write.kv_write_vmem_bytes(16384, 64, PAGE) > 64 * 2**20
    shapes = [
        jax.ShapeDtypeStruct((PAGES, PAGE, 4, 128), jnp.uint8),
        jax.ShapeDtypeStruct((PAGES, PAGE // 4, 4, 128), jnp.uint8),
        jax.ShapeDtypeStruct((16384, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((16384, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((64,), jnp.int32),
        jax.ShapeDtypeStruct((64 * PAGES_PER_SEQ,), jnp.int32),
        jax.ShapeDtypeStruct((65,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    ]
    with (
        jax.sharding.use_abstract_mesh(v6e_mesh()),
        pytest.raises(NotImplementedError, match="keeps a step's latents in VMEM"),
    ):
        jax.eval_shape(tensorcore_kv_write.write_kv, *shapes)


def _inputs(**changes):
    """`write_kv_parts`' array arguments as shapes, with `changes` applied."""
    i32 = jnp.int32
    args = dict(
        cache_nope=jax.ShapeDtypeStruct((PAGES, PAGE, 4, 128), jnp.uint8),
        cache_rope=jax.ShapeDtypeStruct((PAGES, PAGE // 4, 4, 128), jnp.uint8),
        kv_c=jax.ShapeDtypeStruct((NUM_TOKENS, 512), jnp.bfloat16),
        k_pe=jax.ShapeDtypeStruct((NUM_TOKENS, 64), jnp.bfloat16),
        seq_lens=jax.ShapeDtypeStruct((SLOTS,), i32),
        block_tables=jax.ShapeDtypeStruct((SLOTS * PAGES_PER_SEQ,), i32),
        query_start_loc=jax.ShapeDtypeStruct((SLOTS + 1,), i32),
    )
    for name, (shape, dtype) in changes.items():
        args[name] = jax.ShapeDtypeStruct(shape, dtype)
    return args


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"cache_nope": ((PAGES, PAGE, 512), jnp.uint8)}, "cache_nope must be"),
        ({"cache_nope": ((PAGES, 254, 4, 128), jnp.uint8)}, "page_size must be"),
        ({"cache_rope": ((PAGES, PAGE, 4, 128), jnp.uint8)}, "cache_rope must be"),
        ({"kv_c": ((NUM_TOKENS, 512), jnp.float32)}, "kv_c must be"),
        ({"k_pe": ((NUM_TOKENS, 128), jnp.bfloat16)}, "k_pe must be"),
        ({"seq_lens": ((SLOTS,), jnp.int16)}, "seq_lens must be"),
        ({"block_tables": ((SLOTS * PAGES_PER_SEQ + 1,), jnp.int32)}, "whole rows"),
        ({"query_start_loc": ((SLOTS,), jnp.int32)}, "query_start_loc must be"),
    ],
)
def test_write_kv_refuses_inputs_it_cant_write(changes, match):
    # The checks run before any chip query, so no mesh is needed.
    with pytest.raises(ValueError, match=match):
        tensorcore_kv_write.write_kv_parts(**_inputs(**changes))


def test_write_kv_refuses_a_scale_that_isnt_positive():
    with pytest.raises(ValueError, match="k_scale must be positive"):
        tensorcore_kv_write.write_kv_parts(**_inputs(), k_scale=0.0)


@pytest.mark.tpu_test
def test_write_kv_compiles_at_the_largest_step_it_admits():
    """The largest step (in 256-token units, 8 slots) that the VMEM estimate
    admits compiles on this chip, so the estimate leaves the compiler room."""
    limit = tensorcore_kv_write._vmem_limit()
    tokens = 256
    while tensorcore_kv_write.kv_write_vmem_bytes(tokens + 256, SLOTS, PAGE) <= limit:
        tokens += 256
    args = _inputs(
        kv_c=((tokens, 512), jnp.bfloat16), k_pe=((tokens, 64), jnp.bfloat16)
    )
    distribution = jax.ShapeDtypeStruct((3,), jnp.int32)
    jax.jit(tensorcore_kv_write.write_kv, donate_argnums=(0, 1)).lower(
        *args.values(), distribution
    ).compile()
