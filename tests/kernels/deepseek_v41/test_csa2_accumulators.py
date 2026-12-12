# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Check async accumulator reuse against synchronous attention math."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import encode_csa2_kv
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import (
    csa2_pipeline,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.reference import prefill_reference


def _decode_inputs(batch, heads, page_size):
    rng = np.random.default_rng(83)
    tokens = batch * 6

    def random(shape):
        return jnp.asarray(rng.normal(size=shape) * 0.2, jnp.bfloat16)

    first = jnp.array([190, 1024, 0][:batch], jnp.int32)
    positions = (first[:, None] + jnp.arange(6)).reshape(-1)
    starts = jnp.arange(batch + 1, dtype=jnp.int32) * 6
    words, scales = encode_csa2_kv(random((tokens * 512, 512)))
    pages_per_seq = max(4, 256 // page_size)
    swa = random((1 + batch * pages_per_seq, page_size, 512)).at[0].set(0)
    base = jnp.maximum(0, first - 127) // page_size * page_size
    minimum = jnp.maximum(0, first - 80)
    metadata = jnp.concatenate(
        (
            base[:, None],
            minimum[:, None],
            jnp.arange(1, batch * pages_per_seq + 1, dtype=jnp.int32).reshape(
                batch, pages_per_seq
            ),
        ),
        axis=1,
    )
    angles = jnp.asarray(rng.normal(size=(tokens, 64)), jnp.float32)
    rope = jnp.stack(
        (
            jnp.repeat(jnp.cos(angles), 2, axis=1),
            jnp.repeat(jnp.sin(angles), 2, axis=1),
        ),
        axis=1,
    )
    counts = jnp.resize(jnp.array([0, 1, 17, 127, 511, 512], jnp.int32), tokens)
    args = (
        random((tokens, heads, 512)),
        words.reshape(tokens, 512, 128),
        scales.reshape(tokens, 512),
        swa,
        starts,
        positions,
        jnp.linspace(-1, 1, heads, dtype=jnp.float32),
        rope,
    )
    return args, dict(
        swa_metadata=metadata,
        swa_bounds=None,
        main_lengths=counts,
        scale=512**-0.5,
        compress_ratio=2,
        bq=6,
    )


@pytest.mark.parametrize("bq", [1, 6])
def test_decode_traces_on_pinned_jax(bq):
    args, kwargs = _decode_inputs(2, 8, 64)
    kwargs["bq"] = bq
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("core",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs))(*args)
        assert traced.out_avals[0].shape == args[0].shape


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "batch,heads,page_size",
    [(1, 8, 64), (2, 64, 32), (2, 64, 64), (3, 24, 128), (2, 128, 256)],
)
def test_decode_matches_ragged_reference_with_authoritative_counts(
    batch, heads, page_size
):
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled decode accumulator operations require TPU")
    args, kwargs = _decode_inputs(batch, heads, page_size)
    expected = prefill_reference(
        *args,
        swa_metadata=kwargs["swa_metadata"],
        main_lengths=kwargs["main_lengths"],
        swa_bounds=kwargs["swa_bounds"],
        scale=kwargs["scale"],
    )
    actual = csa2(*args, **kwargs)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(expected, np.float32),
        atol=3e-3,
        rtol=2e-2,
    )


@pytest.mark.tpu_test
def test_decode_gather_and_reuse_preserve_valid_counts():
    if jax.default_backend() != "tpu":
        pytest.skip("Decode gather requires TPU SparseCore")
    args, kwargs = _decode_inputs(2, 8, 64)
    q, words, scales, swa, starts, positions, sink, rope = args
    counts = kwargs["main_lengths"]
    records = jnp.arange(q.shape[0] * 512, dtype=jnp.int32).reshape(-1, 512)
    records = jnp.where(jnp.arange(512) < counts[:, None], records, -1)
    output, gathered, gathered_scales = csa2_pipeline(
        q,
        words.reshape(-1, 128),
        scales.reshape(-1),
        records,
        swa,
        starts,
        positions,
        sink,
        rope,
        kwargs["swa_metadata"],
        None,
        counts,
        chunk_size=q.shape[0],
        bq=6,
        scale=512**-0.5,
        compress_ratio=2,
    )
    expected_words = jnp.where(records[..., None] >= 0, words, 0)
    expected_scales = jnp.where(records >= 0, scales, 0)
    np.testing.assert_array_equal(gathered, expected_words)
    np.testing.assert_array_equal(gathered_scales, expected_scales)
    expected = csa2(*args, **kwargs)
    np.testing.assert_allclose(output, expected, atol=3e-3, rtol=2e-2)
    reused = csa2(q, gathered, gathered_scales, *args[3:], **kwargs)
    np.testing.assert_array_equal(reused, output)


@pytest.mark.tpu_test
@pytest.mark.parametrize("stale_value", [-16.0, 16.0])
def test_decode_ignores_finite_swa_outside_visible_window(stale_value):
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled decode accumulator operations require TPU")
    args, kwargs = _decode_inputs(2, 64, 64)
    expected = csa2(*args, **kwargs)
    cache = np.asarray(args[3]).copy()
    visible = np.zeros(cache.shape[:2], dtype=bool)
    for seq, first in enumerate(np.asarray(args[5])[::6]):
        base, minimum, *pages = np.asarray(kwargs["swa_metadata"])[seq]
        for column, page in enumerate(pages):
            positions = base + column * 64 + np.arange(64)
            visible[page] |= (positions >= max(first - 127, minimum)) & (
                positions < first + 6
            )
    # The cache owner is zero-initialized and stores finite BF16 values.
    cache[~visible] = stale_value
    stale = (*args[:3], jnp.asarray(cache), *args[4:])
    actual = csa2(*stale, **kwargs)
    assert np.isfinite(np.asarray(actual, np.float32)).all()
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=2e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("heads", [8, 16, 32, 64, 96, 104, 128])
def test_csa2_accumulator_pipeline_matches_reference(heads: int) -> None:
    """Cover both accumulator layouts and every one-to-six-query tail."""
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled accumulator operations require TPU")
    rng = np.random.default_rng(107)
    starts = np.array([0, 1, 3, 6, 10, 15, 21], np.int32)
    tokens = 23
    positions = np.zeros(tokens, np.int32)
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        positions[start:end] = np.arange(20, 20 + end - start)

    def random(shape: tuple[int, ...]) -> jax.Array:
        return jnp.asarray(rng.normal(size=shape) * 0.2, jnp.bfloat16)

    q = random((tokens, heads, 512))
    main = random((tokens, 512, 4, 128)).astype(jnp.float8_e4m3fn)
    bits = jax.lax.bitcast_convert_type(main, jnp.uint8).astype(jnp.uint32)
    main = jnp.bitwise_or.reduce(
        bits << (8 * jnp.arange(4, dtype=jnp.uint32))[None, None, :, None], axis=2
    ).view(jnp.int32)
    scales = jnp.ones((tokens, 512), jnp.float32)
    swa = jnp.concatenate((jnp.zeros((1, 64, 512), jnp.bfloat16), random((2, 64, 512))))
    metadata = jnp.tile(jnp.array([[0, 0, 1, 2]], jnp.int32), (len(starts) - 1, 1))
    angles = jnp.repeat(jnp.asarray(rng.normal(size=(tokens, 32)) * 0.1), 2, -1)
    signed_sin = jnp.sin(angles) * jnp.tile(jnp.array([1, -1]), 32)
    rope = jnp.stack(
        (
            jnp.concatenate((jnp.ones_like(angles), jnp.cos(angles)), -1),
            jnp.concatenate((jnp.zeros_like(angles), signed_sin), -1),
        ),
        1,
    )
    lengths = jnp.resize(jnp.array([0, 1, 127, 511, 512], jnp.int32), tokens)
    args = (
        q,
        main,
        scales,
        swa,
        jnp.asarray(starts),
        jnp.asarray(positions),
        jnp.linspace(-1, 1, heads, dtype=jnp.float32),
        rope,
    )
    expected = prefill_reference(*args, main_lengths=lengths, swa_metadata=metadata)
    actual = csa2(*args, bq=6, main_lengths=lengths, swa_metadata=metadata)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(expected, np.float32),
        atol=3e-3,
        rtol=2e-2,
    )
    np.testing.assert_array_equal(actual[21:], 0)


@pytest.mark.parametrize("valid_tokens", [0, 1])
def test_single_tile_attention_traces_through_final_drain(valid_tokens):
    args, kwargs = _decode_inputs(1, 8, 64)
    q, words, scales, swa, _, positions, sink, rope = args
    args = (
        q[:1],
        words[:1],
        scales[:1],
        swa,
        jnp.array([0, valid_tokens], jnp.int32),
        positions[:1],
        sink,
        rope[:1],
    )
    kwargs["main_lengths"] = kwargs["main_lengths"][:1]
    mesh = jax.sharding.AbstractMesh(
        (1,), ("core",), abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu")
    )
    with jax.sharding.use_abstract_mesh(mesh):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs))(*args)
    assert traced.out_avals[0].shape == (1, 8, 512)
    assert traced.out_avals[0].dtype == jnp.bfloat16
    if jax.default_backend() == "tpu":
        expected = prefill_reference(
            *args,
            swa_metadata=kwargs["swa_metadata"],
            main_lengths=kwargs["main_lengths"],
        )
        np.testing.assert_allclose(
            csa2(*args, **kwargs), expected, atol=3e-3, rtol=3e-2
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tiles", [1, 2, 3, 4, 5, 7, 8, 9])
def test_shared_tile_loop_preserves_buffer_wraparound(tiles):
    """Exercise startup, both buffer rings, and every final input-buffer slot."""
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    args, kwargs = _decode_inputs(1, 8, 64)
    q, words, scales, swa, _, positions, sink, rope = args
    tokens = tiles * 2
    indices = jnp.arange(tokens) % q.shape[0]
    args = (
        q[indices],
        words[indices],
        scales[indices],
        swa,
        jnp.array([0, 0, tokens], jnp.int32),
        positions[0] + jnp.arange(tokens),
        sink,
        rope[indices],
    )
    metadata = jnp.repeat(kwargs["swa_metadata"], 2, axis=0)
    lengths = kwargs["main_lengths"][indices]
    expected = prefill_reference(*args, swa_metadata=metadata, main_lengths=lengths)

    def run():
        return csa2(
            *args,
            swa_metadata=metadata,
            main_lengths=lengths,
            bq=2,
        )

    actual = run()
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
    # A staged RHS left unconsumed at return can corrupt the next invocation.
    for _ in range(3):
        np.testing.assert_array_equal(run(), actual)
