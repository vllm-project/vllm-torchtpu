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
"""The dense bf16 matmuls against an f32 product of the same bf16 values (only
the accumulation order differs): on a TPU, and at small shapes in the Pallas
interpreter."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_interpreter
from vllm_torchtpu.kernels import dense_matmul


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens, n, k, out_dtype",
    [
        (16, 512, 3072, jnp.float32),  # decode, Hy4-Flash's router logits
        (16, 1536, 3072, jnp.bfloat16),  # decode, its latent down projection
        (600, 3072, 1536, jnp.bfloat16),  # a partial last token block (up)
        (512, 512, 3072, jnp.float32),  # two whole token blocks
    ],
)
def test_dense_matmul_matches_an_f32_product(num_tokens, n, k, out_dtype):
    rng = np.random.default_rng(num_tokens + n)
    x = rng.standard_normal((num_tokens, k)).astype(jnp.bfloat16)
    w = (rng.standard_normal((n, k)) * k**-0.5).astype(jnp.bfloat16)

    got = dense_matmul.dense_matmul(jnp.asarray(x), jnp.asarray(w), out_dtype=out_dtype)

    assert got.shape == (num_tokens, n) and got.dtype == out_dtype
    want = x.astype(np.float32) @ w.astype(np.float32).T
    got = np.asarray(got, np.float32)
    if out_dtype == jnp.bfloat16:
        # The f32 sum, rounded once (or, near a tie, the other way).
        np.testing.assert_allclose(got, want, rtol=2.0**-8, atol=1e-6)
    else:
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens",
    [16, 600],  # decode; a partial last token block
)
def test_dense_matmul_adds_the_addend_as_a_bf16_add(num_tokens):
    # Hy4-Flash's latent up projection plus the shared expert's output.
    rng = np.random.default_rng(num_tokens)
    x = jnp.asarray(rng.standard_normal((num_tokens, 1536)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((3072, 1536)) * 1536**-0.5, jnp.bfloat16)
    addend = jnp.asarray(rng.standard_normal((num_tokens, 3072)), jnp.bfloat16)

    got = dense_matmul.dense_matmul(x, w, addend)

    assert got.shape == (num_tokens, 3072) and got.dtype == jnp.bfloat16
    product = dense_matmul.dense_matmul(x, w)
    want = product + addend  # the bf16 add the addend replaces
    np.testing.assert_array_equal(
        np.asarray(got, np.float32), np.asarray(want, np.float32)
    )


def test_dense_matmuls_match_an_f32_product_in_the_interpreter():
    """The same checks on a host with no TPU: a bf16 product, one with an
    addend, and a streamed one with partial token and weight blocks."""
    with v6e_interpreter():
        test_dense_matmul_matches_an_f32_product(24, 256, 512, jnp.bfloat16)
        test_dense_matmul_adds_the_addend_as_a_bf16_add(16)
        test_streamed_dense_matmul_matches_an_f32_product(600, 1152, 512, jnp.float32)


@pytest.mark.tpu_test
def test_dense_matmul_rejects_a_weight_too_large_for_vmem():
    x = jnp.zeros((16, 8192), jnp.bfloat16)
    w = jnp.zeros((8192, 8192), jnp.bfloat16)  # 128 MiB
    with pytest.raises(NotImplementedError, match="keeps its weight in VMEM"):
        dense_matmul.dense_matmul(x, w)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens, n, k, out_dtype",
    [
        (16, 15104, 3072, jnp.bfloat16),  # Hy4-Flash's lm_head shard, decode
        (600, 1152, 512, jnp.float32),  # partial token and weight blocks
    ],
)
def test_streamed_dense_matmul_matches_an_f32_product(num_tokens, n, k, out_dtype):
    rng = np.random.default_rng(num_tokens + n)
    x = rng.standard_normal((num_tokens, k)).astype(jnp.bfloat16)
    w = (rng.standard_normal((n, k)) * k**-0.5).astype(jnp.bfloat16)

    got = dense_matmul.streamed_dense_matmul(
        jnp.asarray(x), jnp.asarray(w), out_dtype=out_dtype
    )

    assert got.shape == (num_tokens, n) and got.dtype == out_dtype
    want = x.astype(np.float32) @ w.astype(np.float32).T
    got = np.asarray(got, np.float32)
    rtol = 2.0**-8 if out_dtype == jnp.bfloat16 else 1e-5
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-5)


@pytest.mark.tpu_test
def test_dense_matmuls_estimate_their_flops_and_bytes():
    x, w = jnp.zeros((16, 3072), jnp.bfloat16), jnp.zeros((1536, 3072), jnp.bfloat16)
    got = kernel_cost_estimates(dense_matmul.dense_matmul, x, w)["dense_matmul"]
    assert got["flops"] == 2 * 16 * 3072 * 1536
    assert got["bytes_accessed"] == (16 * 3072 + 1536 * 3072 + 16 * 1536) * 2

    # 600 tokens are two blocks of 512: the weight streams in twice.
    x, w = jnp.zeros((600, 3072), jnp.bfloat16), jnp.zeros((2048, 3072), jnp.bfloat16)
    got = kernel_cost_estimates(
        lambda x, w: dense_matmul.streamed_dense_matmul(x, w, out_dtype=jnp.float32),
        x,
        w,
    )["streamed_dense_matmul"]
    assert got["flops"] == 2 * 600 * 3072 * 2048
    assert (
        got["bytes_accessed"] == 600 * 3072 * 2 + 2 * 2048 * 3072 * 2 + 600 * 2048 * 4
    )


V6E, V7X = 128 * 2**20, 64 * 2**20  # VMEM bytes per TensorCore


@pytest.mark.parametrize("vmem", [V6E, V7X])
def test_hy4_flash_shapes_keep_the_default_blocks(vmem):
    # The router logits, the latent down and up (with the shared expert's
    # addend) projections at a 8,192-token step, and the lm_head shard.
    assert dense_matmul.dense_block(8192, 3072, 512, 4, False, 256, vmem) == 256
    assert dense_matmul.dense_block(8192, 3072, 1536, 2, False, 256, vmem) == 256
    assert dense_matmul.dense_block(8192, 1536, 3072, 2, True, 256, vmem) == 256
    assert dense_matmul.streamed_blocks(512, 3072, 15104, 2, 512, 1024, vmem) == (
        512,
        1024,
    )


def test_dense_block_shrinks_to_fit_vmem():
    # A 32 MiB weight passes the quarter-of-VMEM gate on a v6e; 256 tokens of
    # f32 output would take 60.8 MB of the 48 MiB limit, 128 take 47.2 MB.
    assert dense_matmul.dense_block(512, 2048, 8192, 4, False, 256, V6E) == 128
    assert dense_matmul.dense_block(512, 2048, 8192, 2, True, 256, V6E) == 128
    with pytest.raises(NotImplementedError, match="above its 0 MiB limit"):
        dense_matmul.dense_block(512, 2048, 8192, 4, False, 256, 2**20)


def test_streamed_blocks_shrink_the_weight_rows_first():
    # [1024, 6144] tokens and a [15104, 6144] weight on a v7x: 41.9 MB at
    # (512, 1024) is above the 32 MiB limit; 512 weight rows fit.
    assert dense_matmul.streamed_blocks(1024, 6144, 15104, 2, 512, 1024, V7X) == (
        512,
        512,
    )
    # A 4 MiB limit: the rows stop at 128 (3 MiB of weight blocks), then 32
    # tokens fit.
    assert dense_matmul.streamed_blocks(1024, 6144, 15104, 2, 512, 1024, 8 * 2**20) == (
        32,
        128,
    )
    with pytest.raises(NotImplementedError, match="above its 0 MiB limit"):
        dense_matmul.streamed_blocks(1024, 6144, 15104, 2, 512, 1024, 2**20)
