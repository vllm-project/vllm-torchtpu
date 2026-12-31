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
"""The int8 lm_head argmax against an f64 product of the rows with the
dequantized weight (only the rows' quantization differs): on a TPU, and at a
small shape in the Pallas interpreter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_interpreter
from vllm_torchtpu.kernels import int8_top_tokens as itt


def _rows(rng, num_rows, k):
    # Hidden-like rows: unit scale with a few large channels.
    x = rng.standard_normal((num_rows, k)).astype(np.float32)
    x[:, rng.choice(k, 4, replace=False)] *= 30.0
    return x.astype(jnp.bfloat16)


@pytest.mark.tpu_test
def test_quantize_rows_is_within_half_a_step():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((300, 256)) * 0.02).astype(jnp.bfloat16)
    w[7] = 0  # an all-zero row keeps scale 1

    wq, scale = itt.quantize_rows(jnp.asarray(w))

    assert wq.dtype == jnp.int8 and scale.shape == (1, 300)
    wq, scale = np.asarray(wq, np.float32), np.asarray(scale)[0]
    assert np.abs(wq).max() == 127 and scale[7] == 1.0
    err = np.abs(wq * scale[:, None] - w.astype(np.float32))
    # Half a step, give or take the TPU's f32 division (not correctly
    # rounded: 63.499996 can round to 64).
    assert np.all(err <= scale[:, None] * (0.5 + 1e-5))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_rows, n, valid, block_rows",
    [
        (8, 15104, 15104, 2048),  # Hy4-Flash's lm_head shard, 8 drafts
        (1, 15104, 15104, 2048),  # one row
        (13, 2944, 2900, 1024),  # a partial last block; masked rows
        (64, 4096, 4096, 1024),  # c64
    ],
)
def test_int8_top_tokens_finds_the_largest_logit(num_rows, n, valid, block_rows):
    rng = np.random.default_rng(num_rows + n)
    k = 3072 if n == 15104 else 512
    x = _rows(rng, num_rows, k)
    w = (rng.standard_normal((n, k)) * k**-0.5).astype(jnp.bfloat16)
    # Row 0's best weight row, scaled up, sits past `valid`, where it must
    # lose.
    if valid < n:
        x64 = x.astype(np.float64)
        top = (x64 @ w.astype(np.float64).T).argmax(1)
        w[n - 1] = (w[top[0]].astype(np.float32) * 4).astype(jnp.bfloat16)
    wq, scale = itt.quantize_rows(jnp.asarray(w))

    val, idx = itt.int8_top_tokens(
        jnp.asarray(x), wq, scale, valid=valid, block_rows=block_rows
    )

    assert val.shape == idx.shape == (num_rows, 1)
    val, idx = np.asarray(val)[:, 0], np.asarray(idx)[:, 0]
    deq = np.asarray(wq, np.float64) * np.asarray(scale, np.float64).T
    logits = x.astype(np.float64) @ deq.T
    logits[:, valid:] = -np.inf
    best = logits.max(1)
    # Two int8 parts keep about 15 bits of each row.
    tol = np.abs(x.astype(np.float64)).max(1) * np.abs(deq).sum(1).max() * 2.0**-15
    assert np.all(idx < valid)
    np.testing.assert_array_less(np.abs(val - best), tol)
    chosen = logits[np.arange(num_rows), idx]
    np.testing.assert_array_less(best - chosen, 2 * tol)
    # Where the best leads the runner-up by more than the error, it is exact.
    second = np.sort(logits, 1)[:, -2]
    clear = best - second > 2 * tol
    np.testing.assert_array_equal(idx[clear], logits.argmax(1)[clear])


def test_int8_top_tokens_finds_the_tokens_in_the_interpreter():
    """The same checks on a host with no TPU: the largest logit, and the sum
    and runner-up outputs, over a partial last block with masked rows."""
    with v6e_interpreter():
        test_int8_top_tokens_finds_the_largest_logit(13, 2944, 2900, 1024)
        test_int8_top_tokens_sums_the_softmax_denominator(2900, 1024)
        test_int8_top_tokens_finds_the_runner_up(13, 2944, 2900, 1024)


@pytest.mark.tpu_test
def test_int8_top_tokens_keeps_the_first_of_tied_rows():
    rng = np.random.default_rng(1)
    k, n = 512, 3072
    x = _rows(rng, 8, k)
    w = (rng.standard_normal((n, k)) * k**-0.5).astype(jnp.bfloat16)
    # The same best row in one block (300, 700) and a later one (2500).
    w[0] = (x[0].astype(np.float32) * 0.1).astype(jnp.bfloat16)
    w[[300, 700, 2500]] = w[0]
    w[0] = 0
    wq, scale = itt.quantize_rows(jnp.asarray(w))

    _, idx = itt.int8_top_tokens(jnp.asarray(x), wq, scale, block_rows=1024)

    assert int(np.asarray(idx)[0, 0]) == 300


@pytest.mark.tpu_test
def test_int8_top_tokens_estimates_its_flops_and_bytes():
    x = jnp.zeros((8, 3072), jnp.bfloat16)
    wq, scale = jnp.zeros((15104, 3072), jnp.int8), jnp.ones((1, 15104), jnp.float32)
    got = kernel_cost_estimates(itt.int8_top_tokens, x, wq, scale)["int8_top_tokens"]
    # The rows pad to an int8 tile's 32; both parts go through one matmul.
    assert got["flops"] == 2 * 2 * 32 * 3072 * 15104
    assert got["bytes_accessed"] == 32 * 3072 * 2 + 15104 * 3072 + 15104 * 4 + 32 * 8


@pytest.mark.tpu_test
@pytest.mark.parametrize("valid, block_rows", [(15104, 2048), (2900, 1024)])
def test_int8_top_tokens_sums_the_softmax_denominator(valid, block_rows):
    rng = np.random.default_rng(2)
    n, k = (15104, 3072) if valid == 15104 else (2944, 512)
    # Logits a few units apart, as an lm_head's are, so the sum is not 1.
    x = _rows(rng, 5, k)
    w = (rng.standard_normal((n, k)) * 3 * k**-0.5).astype(jnp.bfloat16)
    wq, scale = itt.quantize_rows(jnp.asarray(w))

    val, idx, total = itt.int8_top_tokens(
        jnp.asarray(x), wq, scale, valid=valid, block_rows=block_rows, with_sum=True
    )

    assert total.shape == (5, 1)
    deq = np.asarray(wq, np.float64) * np.asarray(scale, np.float64).T
    logits = (x.astype(np.float64) @ deq.T)[:, :valid]
    want = np.exp(logits - logits.max(1, keepdims=True)).sum(1)
    assert np.all(want > 1.1)
    # f32 sums of ~15k exps of logits ~15 bits exact: well within 1%.
    np.testing.assert_allclose(np.asarray(total)[:, 0], want, rtol=5e-3)
    _, plain_idx = itt.int8_top_tokens(
        jnp.asarray(x), wq, scale, valid=valid, block_rows=block_rows
    )
    np.testing.assert_array_equal(np.asarray(idx), np.asarray(plain_idx))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_rows, n, valid, block_rows",
    [(8, 15104, 15104, 2048), (13, 2944, 2900, 1024)],
)
def test_int8_top_tokens_finds_the_runner_up(num_rows, n, valid, block_rows):
    rng = np.random.default_rng(3 + n)
    k = 3072 if n == 15104 else 512
    x = _rows(rng, num_rows, k)
    w = (rng.standard_normal((n, k)) * 3 * k**-0.5).astype(jnp.bfloat16)
    # Row 0's best and second best in one block, row 1's in two: weight rows
    # on channels only row 0 (a) or row 1 (b) has.
    a, b = 1, 2
    x[:, [a, b]] = 0
    x[0, a] = x[1, b] = 50
    for row, chan, size in ((5, a, 2.0), (9, a, 1.6), (17, b, 2.0), (n - 200, b, 1.6)):
        w[row] = 0
        w[row, chan] = size
    wq, scale = itt.quantize_rows(jnp.asarray(w))

    val, idx, total, val2, idx2 = itt.int8_top_tokens(
        jnp.asarray(x),
        wq,
        scale,
        valid=valid,
        block_rows=block_rows,
        with_sum=True,
        with_second=True,
    )

    val2, idx2 = np.asarray(val2)[:, 0], np.asarray(idx2)[:, 0]
    idx = np.asarray(idx)[:, 0]
    deq = np.asarray(wq, np.float64) * np.asarray(scale, np.float64).T
    logits = x.astype(np.float64) @ deq.T
    logits[:, valid:] = -np.inf
    order = np.argsort(-logits, 1, kind="stable")
    tol = np.abs(x.astype(np.float64)).max(1) * np.abs(deq).sum(1).max() * 2.0**-15
    assert np.all(idx2 != idx) and np.all(idx2 < valid)
    second = logits[np.arange(num_rows), order[:, 1]]
    np.testing.assert_array_less(np.abs(val2 - second), tol)
    np.testing.assert_array_equal(idx2[:2], [9, n - 200])
    third = logits[np.arange(num_rows), order[:, 2]]
    clear = (second - third > 2 * tol) & (logits.max(1) - second > 2 * tol)
    np.testing.assert_array_equal(idx2[clear], order[clear, 1])
    # The first outputs are unchanged by the runner-up's.
    plain = itt.int8_top_tokens(
        jnp.asarray(x), wq, scale, valid=valid, block_rows=block_rows, with_sum=True
    )
    np.testing.assert_array_equal(np.asarray(plain[1])[:, 0], idx)
    np.testing.assert_array_equal(np.asarray(plain[2]), np.asarray(total))


V6E, V7X = 128 * 2**20, 64 * 2**20  # VMEM bytes per TensorCore


@pytest.mark.parametrize("vmem", [V6E, V7X])
def test_top_tokens_rows_keep_hy4_flashs_block(vmem):
    # 32 padded rows against the [15104, 3072] lm_head shard: 15.4 MB.
    assert itt.top_tokens_rows(32, 3072, 15104, 2048, vmem) == 2048


def test_top_tokens_rows_shrink_to_fit_vmem():
    # 32 rows at k = 8192 on a v7x: 2,048 weight rows need 36.6 MB of the
    # 32 MiB limit, 1,024 need 19.8 MB.
    assert itt.top_tokens_rows(32, 8192, 15104, 2048, V7X) == 1024
    with pytest.raises(NotImplementedError, match="above its 0 MiB limit"):
        itt.top_tokens_rows(32, 8192, 15104, 2048, 2**20)


def test_int8_top_tokens_needs_an_int8_mxu():
    """Traced for a v7x, whose MXU has no int8 x int8 (JAX's
    `TpuInfo.is_matmul_supported`), on any host."""
    v7x = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    shapes = (
        jax.ShapeDtypeStruct((8, 3072), jnp.bfloat16),
        jax.ShapeDtypeStruct((15104, 3072), jnp.int8),
        jax.ShapeDtypeStruct((1, 15104), jnp.float32),
    )
    with (
        use_abstract_mesh(v7x),
        pytest.raises(NotImplementedError, match="int8 by int8"),
    ):
        jax.eval_shape(itt.int8_top_tokens, *shapes)
