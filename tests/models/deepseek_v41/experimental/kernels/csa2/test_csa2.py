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
"""Unit tests for the DeepSeek-V4.1 unified CSA2 decode and prefill kernel."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.cache import (
    encode_csa2_kv,
    prepare_swa_metadata,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.csa2 import (
    build_query_tiles,
    csa2,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.paged_swa import (
    swa_word_pages,
    write_swa_word_pool,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.pipeline import (
    csa2_pipeline,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.reference import (
    prefill_reference,
)


def _tpu7x_abstract_mesh():
    return jax.sharding.AbstractMesh(
        (1,),
        ("core",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )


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


def _make_paged_decode_inputs(
    batch=48, num_tokens=128, heads=64, varied_counts=False, page_size=64
):
    """Build host NumPy inputs with shuffled SWA pages and packed FP8 main KV."""
    rng = np.random.default_rng(83)
    total = batch * num_tokens

    def random(shape):
        return (rng.standard_normal(shape, dtype=np.float32) * 0.2).astype(
            ml_dtypes.bfloat16
        )

    words = np.empty((total, 512, 128), np.int32)
    for start in range(0, total, 32):
        stop = min(start + 32, total)
        fp8 = (
            rng.standard_normal((stop - start, 512, 4, 128), dtype=np.float32) * 4
        ).astype(ml_dtypes.float8_e4m3fn)
        bits = fp8.view(np.uint8).astype(np.uint32)
        words[start:stop] = np.bitwise_or.reduce(
            bits << (8 * np.arange(4, dtype=np.uint32))[None, None, :, None], axis=2
        ).view(np.int32)
    first = 2048 + (np.arange(batch, dtype=np.int32) * 31) % page_size
    if varied_counts:
        first[: min(batch, 3)] = np.array([0, 126, 191], np.int32)[: min(batch, 3)]
    left = np.maximum(0, first - 127)
    base = left // page_size * page_size
    columns = (127 + num_tokens + 2 * (page_size - 1)) // page_size
    ids = rng.permutation(np.arange(1, batch * columns + 1, dtype=np.int32))
    swa = random((1 + batch * columns, page_size, 512))
    swa[0] = 0
    angles = rng.standard_normal((total, 64), dtype=np.float32)
    rope = np.stack(
        (
            np.repeat(np.cos(angles), 2, axis=1),
            np.repeat(np.sin(angles), 2, axis=1)
            * np.tile(np.array([1, -1], np.float32), 64),
        ),
        axis=1,
    )
    counts = (
        np.resize(np.array([0, 1, 17, 127, 511, 512], np.int32), total)
        if varied_counts
        else np.full(total, 512, np.int32)
    )
    minimum = np.maximum(left, first - 80) if varied_counts else left
    return dict(
        q=random((total, heads, 512)),
        main_kv=words,
        main_kv_scale=rng.uniform(0.01, 0.025, (total, 512)).astype(np.float32),
        swa_kv=swa,
        starts=np.arange(batch + 1, dtype=np.int32) * num_tokens,
        positions=(first[:, None] + np.arange(num_tokens, dtype=np.int32)).reshape(-1),
        sink=np.linspace(-1, 1, heads, dtype=np.float32),
        rope_cache=rope,
        swa_metadata=np.column_stack(
            (base, minimum, ids.reshape(batch, columns))
        ).astype(np.int32),
        main_lengths=counts,
    )


def _numpy_paged_reference(inputs, token_ids, seq_ids=None):
    result = []
    for idx, token in enumerate(token_ids):
        seq = (
            int(seq_ids[idx])
            if seq_ids is not None
            else int(np.searchsorted(inputs["starts"], token, side="right") - 1)
        )
        words = inputs["main_kv"][token].view(np.uint32)
        bits = np.stack([(words >> (8 * g)).astype(np.uint8) for g in range(4)], 1)
        main = bits.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(512, 512)
        main *= inputs["main_kv_scale"][token, :, None]
        main = main[: inputs["main_lengths"][token]]
        table = inputs["swa_metadata"][seq]
        swa = inputs["swa_kv"][table[2:]].astype(np.float32).reshape(-1, 512)
        position = int(inputs["positions"][token])
        keys = table[0] + np.arange(swa.shape[0])
        visible = (keys >= max(0, position - 127, table[1])) & (keys <= position)
        values = np.concatenate((main, swa[visible]))
        logits = inputs["q"][token].astype(np.float32) @ values.T / np.sqrt(512)
        maximum = np.maximum(np.max(logits, axis=1), inputs["sink"])
        weights = np.exp(logits - maximum[:, None])
        weights /= (weights.sum(axis=1) + np.exp(inputs["sink"] - maximum))[:, None]
        expected = weights @ values
        tail = expected[:, 384:].copy()
        expected[:, 384:] = (
            tail * inputs["rope_cache"][token, 0]
            + tail[:, np.arange(128) ^ 1] * inputs["rope_cache"][token, 1]
        )
        result.append(expected)
    return np.stack(result)


def _serving_verify_inputs(batch, page_size, context, page_stride):
    """DSpark verify inputs shaped like DP8 serving: 6 queries per request."""
    host = _make_paged_decode_inputs(batch, 6, 64, varied_counts=True)
    rng = np.random.default_rng(batch * 1000 + page_size)
    first = context + (np.arange(batch, dtype=np.int32) * 37) % 97
    positions = (first[:, None] + np.arange(6)).reshape(-1).astype(np.int32)
    left = np.maximum(0, first - 127)
    width = (int(first.max()) + 6) // page_size + 1
    live = [
        range(lo // page_size, (hi + 5) // page_size + 1) for lo, hi in zip(left, first)
    ]
    ids = rng.permutation(np.arange(1, 1 + sum(map(len, live)), dtype=np.int32))
    table = np.zeros((batch, width), np.int32)
    for request, columns in enumerate(live):
        table[request, list(columns)], ids = ids[: len(columns)], ids[len(columns) :]
    minimum = np.where(
        np.arange(batch) % 3 == 0,
        0,
        np.where(np.arange(batch) % 3 == 1, first - 80, first),
    ).astype(np.int32)
    metadata, _, _ = prepare_swa_metadata(
        jnp.asarray(table),
        jnp.arange(batch + 1, dtype=jnp.int32) * 6,
        jnp.asarray(positions),
        jnp.asarray(minimum),
        page_size=page_size,
        page_stride=page_stride,
        row_offset=page_stride - page_size,
    )
    pages = int(table.max() + 1) * (page_stride // page_size)
    swa = (rng.standard_normal((pages, page_size, 512), dtype=np.float32) * 0.2).astype(
        host["q"].dtype
    )
    swa[0] = 0
    for request, columns in enumerate(live):
        lo, hi = max(int(left[request]), int(minimum[request])), int(first[request]) + 6
        for column in columns:
            page = table[request, column] * (page_stride // page_size) + (
                page_stride // page_size - 1
            )
            keys = column * page_size + np.arange(page_size)
            swa[page, (keys < lo) | (keys >= hi)] = np.nan
    host.update(positions=positions, swa_kv=swa, swa_metadata=np.asarray(metadata))
    return host


def _prefill_inputs(banked=False, non_causal=False, heads=8, page_size=64):
    rng = np.random.default_rng(103)
    tokens = 27
    starts = np.array([0, 0, 17, 17, 25, 25], np.int32)
    positions = np.array([*range(120, 137), *range(250, 258), 0, 0], np.int32)

    def random(shape):
        return jnp.asarray(rng.normal(size=shape) * 0.2, jnp.bfloat16)

    main = random((tokens, 512, 4, 128)).astype(jnp.float8_e4m3fn)
    bits = jax.lax.bitcast_convert_type(main, jnp.uint8).astype(jnp.uint32)
    words = jnp.bitwise_or.reduce(
        bits << (8 * jnp.arange(4, dtype=jnp.uint32))[None, None, :, None], axis=2
    ).view(jnp.int32)
    base = np.array([0, 0, 0, 64, 0], np.int32)
    visible = np.array([0, 20, 0, 130, 0], np.int32)
    columns = 384 // page_size
    table = np.arange(1, 5 * columns + 1, dtype=np.int32).reshape(5, columns)
    metadata = jnp.asarray(np.column_stack((base, visible, table)))
    swa = random((table.size + 1, page_size, 512)).at[0].set(0)
    bounds = np.array([[0, 0], [0, 137], [0, 0], [123, 258], [0, 0]], np.int32)
    for request in (1, 3):
        absolute = base[request] + np.arange(384).reshape(columns, page_size)
        keep = (absolute >= visible[request]) & (absolute < bounds[request, 1])
        swa = swa.at[table[request]].set(
            jnp.where(keep[..., None], swa[table[request]], jnp.nan)
        )
    if banked:
        split = 3 * columns + 1
        swa = (swa[:split], swa[split:])
    angles = jnp.repeat(jnp.asarray(rng.normal(size=(tokens, 64)), jnp.float32), 2, -1)
    rope = jnp.stack(
        (jnp.cos(angles), jnp.sin(angles) * jnp.tile(jnp.array([1, -1]), 64)), 1
    )
    lengths = jnp.resize(jnp.array([0, 1, 127, 511, 512], jnp.int32), tokens)
    args = (
        random((tokens, heads, 512)),
        words,
        jnp.asarray(rng.uniform(0.1, 0.3, (tokens, 512)), jnp.float32),
        swa,
        jnp.asarray(starts),
        jnp.asarray(positions),
        jnp.linspace(-1, 1, heads, dtype=jnp.float32),
        rope,
    )
    kwargs = dict(
        swa_metadata=metadata,
        main_lengths=lengths,
        swa_bounds=jnp.asarray(bounds) if non_causal else None,
    )
    return args, kwargs


def _numpy_prefill_reference(args, kwargs):
    q, words, scales, swa, starts, positions, sink, rope = args
    q, words, scales, starts, positions, sink, rope = map(
        np.asarray, (q, words, scales, starts, positions, sink, rope)
    )
    banks = (
        tuple(map(np.asarray, swa)) if isinstance(swa, tuple) else (np.asarray(swa),)
    )
    page_size = banks[0].shape[1]
    pages = np.asarray(kwargs["swa_metadata"])
    counts = np.asarray(kwargs["main_lengths"])
    bounds = kwargs["swa_bounds"]
    result = np.zeros(q.shape, np.float32)
    for request, (begin, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        for token in range(begin, end):
            bits = np.stack(
                [(words[token] >> (8 * g)).astype(np.uint8) for g in range(4)], 1
            )
            main = (
                bits.view(np.dtype(jnp.float8_e4m3fn))
                .astype(np.float32)
                .reshape(512, 512)
            )
            main = main[: counts[token]] * scales[token, : counts[token], None]
            left, right = (max(0, positions[token] - 127), positions[token] + 1)
            if bounds is not None:
                left, right = map(int, bounds[request])
            keys = range(max(left, int(pages[request, 1])), right)
            values = []
            for position in keys:
                page = pages[request, 2 + (position - pages[request, 0]) // page_size]
                bank = int(page >= banks[0].shape[0]) if len(banks) == 2 else 0
                page -= banks[0].shape[0] if bank else 0
                values.append(
                    banks[bank][page, position % page_size].astype(np.float32)
                )
            kv = np.concatenate((main, np.array(values).reshape(-1, 512)))
            logits = q[token].astype(np.float32) @ kv.T / np.sqrt(512)
            maximum = np.maximum(logits.max(-1), sink)
            p = np.exp(logits - maximum[:, None])
            p /= (p.sum(-1) + np.exp(sink - maximum))[:, None]
            output = p @ kv
            tail = output[:, 384:].copy()
            output[:, 384:] = (
                tail * rope[token, 0] + tail[:, np.arange(128) ^ 1] * rope[token, 1]
            )
            result[token] = output
    return result


def _single_request_padded_inputs(non_causal, valid_tokens):
    args, kwargs = _prefill_inputs(non_causal=non_causal)
    q, words, scales, swa, _, positions, sink, rope = args

    def padded(x):
        return jnp.pad(x[:17], ((0, 15), *[(0, 0)] * (x.ndim - 1)))

    args = (
        padded(q),
        padded(words),
        padded(scales),
        swa,
        jnp.array([0, valid_tokens], jnp.int32),
        padded(positions),
        sink,
        padded(rope),
    )
    kwargs = dict(
        swa_metadata=kwargs["swa_metadata"][1:2],
        main_lengths=padded(kwargs["main_lengths"]),
        swa_bounds=kwargs["swa_bounds"][1:2] if non_causal else None,
    )
    return args, kwargs


# ---------------------------------------------------------------------------
# CPU trace & tile-plan tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bq", [1, 6, 16])
def test_tile_plan_covers_each_output_once(bq):
    rng = np.random.default_rng(51)
    for lengths in ([0, 0, 0], [1, 0, 17, 0, 5], rng.integers(0, 35, 13)):
        starts = np.r_[0, np.cumsum(lengths)].astype(np.int32)
        tokens = int(starts[-1]) + 3
        tiles, count = build_query_tiles(jnp.asarray(starts), tokens, bq)
        tiles = np.asarray(tiles)[: int(count)]
        coverage = np.zeros(tokens, np.int32)
        boundaries = np.r_[starts, tokens]
        for request, start, size in tiles:
            assert 0 < size <= bq
            assert (
                boundaries[request] <= start < start + size <= boundaries[request + 1]
            )
            coverage[start : start + size] += 1
        np.testing.assert_array_equal(coverage, 1)


@pytest.mark.parametrize("bq", [1, 6])
def test_decode_traces_on_pinned_jax(bq):
    args, kwargs = _decode_inputs(2, 8, 64)
    kwargs["bq"] = bq
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs))(*args)
        assert traced.out_avals[0].shape == args[0].shape


def test_decode_default_main_lengths_traces():
    args, kwargs = _decode_inputs(3, 8, 64)
    kwargs["main_lengths"] = None
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs))(*args)
        assert traced.out_avals[0].shape == args[0].shape


def test_long_decode_traces():
    host = _make_paged_decode_inputs(2, 128, 8, varied_counts=True)
    inputs = jax.tree.map(jnp.asarray, host)
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = jax.make_jaxpr(lambda data: csa2(**data, bq=16))(inputs)
    assert traced.out_avals[0].shape == inputs["q"].shape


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
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs))(*args)
    assert traced.out_avals[0].shape == (1, 8, 512)
    assert traced.out_avals[0].dtype == jnp.bfloat16


@pytest.mark.parametrize("bq,banked,non_causal", [(6, False, False), (16, True, True)])
def test_prefill_traces_dynamic_tile_grid(bq, banked, non_causal):
    args, kwargs = _prefill_inputs(banked, non_causal)
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs, bq=bq))(*args)
    assert traced.out_avals[0].shape == args[0].shape


def _warmup_inputs(tokens, requests):
    args, _ = _prefill_inputs(heads=64, page_size=32)
    q, _, _, swa, _, _, sink, _ = args
    args = (
        jnp.resize(q, (tokens, 64, 512)),
        jnp.zeros((tokens, 512, 128), jnp.int32),
        jnp.zeros((tokens, 512), jnp.float32),
        swa,
        jnp.arange(requests + 1, dtype=jnp.int32),
        jnp.zeros(tokens, jnp.int32),
        sink,
        jnp.broadcast_to(jnp.array([1.0, 0.0])[None, :, None], (tokens, 2, 128)),
    )
    kwargs = dict(
        swa_metadata=jnp.concatenate(
            (jnp.zeros((requests, 2), jnp.int32), jnp.ones((requests, 9), jnp.int32)),
            axis=1,
        ),
        main_lengths=jnp.zeros(tokens, jnp.int32),
    )
    return args, kwargs


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens,requests", [(128, 1), (288, 1), (288, 8)])
def test_warmup_with_mostly_padding_matches_reference(tokens, requests):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    args, kwargs = _warmup_inputs(tokens, requests)
    actual = csa2(*args, **kwargs, bq=6)
    expected = prefill_reference(*args, **kwargs)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
    np.testing.assert_array_equal(actual[requests:], 0)


@pytest.mark.parametrize("tokens", [128, 288])
@pytest.mark.parametrize("requests", [1, 8])
def test_prefill_warmup_with_mostly_padding_traces(tokens, requests):
    args, kwargs = _warmup_inputs(tokens, requests)
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = jax.make_jaxpr(lambda *x: csa2(*x, **kwargs, bq=6))(*args)
    assert traced.out_avals[0].shape == (tokens, 64, 512)


def _trace_swa_only_compress_ratio_zero(swa_args, swa_kwargs):
    return jax.make_jaxpr(
        lambda q, swa, starts, pos, sink, rope: csa2(
            q,
            None,
            None,
            swa,
            starts,
            pos,
            sink,
            rope,
            compress_ratio=0,
            **swa_kwargs,
        )
    )(*swa_args)


def test_swa_only_accepts_compress_ratio_zero_traces():
    args, kwargs = _decode_inputs(2, 8, 64)
    swa_kwargs = {
        k: v for k, v in kwargs.items() if k not in ("main_lengths", "compress_ratio")
    }
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        traced = _trace_swa_only_compress_ratio_zero((args[0], *args[3:]), swa_kwargs)
    assert traced.out_avals[0].shape == args[0].shape


def test_compress_ratio_zero_validation_and_empty_swa_only():
    args, kwargs = _decode_inputs(2, 8, 64)
    swa_kwargs = {
        k: v for k, v in kwargs.items() if k not in ("main_lengths", "compress_ratio")
    }
    empty_args = (
        args[0][:0],
        args[3],
        jnp.zeros_like(args[4]),
        args[5][:0],
        args[6],
        args[7][:0],
    )
    with jax.sharding.use_abstract_mesh(_tpu7x_abstract_mesh()):
        with pytest.raises(ValueError, match="compress_ratio"):
            jax.make_jaxpr(lambda *x: csa2(*x, **{**kwargs, "compress_ratio": 0}))(
                *args
            )
        traced = _trace_swa_only_compress_ratio_zero(empty_args, swa_kwargs)
    assert traced.out_avals[0].shape == (0, 8, 512)


def test_csa2_rejects_non_tpu7x_device():
    args, kwargs = _decode_inputs(1, 8, 64)
    if jax.default_backend() != "tpu":
        with pytest.raises(RuntimeError, match="requires TPU7x"):
            csa2(*args, **kwargs)
    tpu6e_mesh = jax.sharding.AbstractMesh(
        (1,),
        ("core",),
        abstract_device=jax.sharding.AbstractDevice("TPU v6 lite", 1, "tpu"),
    )
    with (
        jax.sharding.use_abstract_mesh(tpu6e_mesh),
        pytest.raises(RuntimeError, match="requires TPU7x"),
    ):
        jax.make_jaxpr(lambda *x: csa2(*x, **kwargs))(*args)


@pytest.mark.parametrize("non_causal", [False, True])
@pytest.mark.parametrize("valid_tokens", [0, 17])
def test_prefill_reference_preserves_trailing_padding(non_causal, valid_tokens):
    args, kwargs = _single_request_padded_inputs(non_causal, valid_tokens)
    actual = prefill_reference(*args, **kwargs)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        _numpy_prefill_reference(args, kwargs),
        atol=3e-3,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(actual[valid_tokens:], 0)


# ---------------------------------------------------------------------------
# TPU decode, accumulator, and prefill parity tests
# ---------------------------------------------------------------------------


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
@pytest.mark.parametrize("compress_ratio", [2, 3])
def test_decode_default_main_lengths_matches_reference(compress_ratio):
    """Verify main_lengths=None derives min((positions + 1) // compress_ratio, 512)."""
    if jax.default_backend() != "tpu":
        pytest.skip("Compiled decode accumulator operations require TPU")
    args, kwargs = _decode_inputs(3, 8, 64)
    first = jnp.array([0, 190, 512 * compress_ratio + 2], jnp.int32)
    positions = (first[:, None] + jnp.arange(6)).reshape(-1)
    base = jnp.maximum(0, first - 127) // 64 * 64
    minimum = jnp.maximum(0, first - 80)
    swa_metadata = kwargs["swa_metadata"].at[:, 0].set(base).at[:, 1].set(minimum)
    args = (*args[:5], positions, *args[6:])
    derived_lengths = jnp.minimum((positions + 1) // compress_ratio, 512)
    expected = prefill_reference(
        *args,
        swa_metadata=swa_metadata,
        main_lengths=derived_lengths,
        swa_bounds=kwargs["swa_bounds"],
        scale=kwargs["scale"],
    )
    actual = csa2(
        *args,
        swa_metadata=swa_metadata,
        swa_bounds=kwargs["swa_bounds"],
        main_lengths=None,
        scale=kwargs["scale"],
        compress_ratio=compress_ratio,
        bq=kwargs["bq"],
    )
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
    if pltpu.get_tpu_info().sparse_core is None:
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


@pytest.mark.tpu_test
@pytest.mark.parametrize("valid_tokens", [0, 1])
def test_single_tile_attention_matches_reference_tpu(valid_tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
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
    expected = prefill_reference(
        *args,
        swa_metadata=kwargs["swa_metadata"],
        main_lengths=kwargs["main_lengths"],
    )
    np.testing.assert_allclose(csa2(*args, **kwargs), expected, atol=3e-3, rtol=3e-2)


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
        return csa2(*args, swa_metadata=metadata, main_lengths=lengths, bq=2)

    actual = run()
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
    for _ in range(3):
        np.testing.assert_array_equal(run(), actual)


@pytest.mark.tpu_test
def test_long_decode_matches_reference():
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _make_paged_decode_inputs(4, 128, 8, varied_counts=True)
    expected = _numpy_paged_reference(host, range(512))
    actual = csa2(**jax.device_put(host), bq=16)
    output = np.asarray(actual, np.float32)
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("batch", [8, 9, 11, 12, 13, 48])
@pytest.mark.parametrize("page_size", [32, 64])
def test_decode_preserves_page_mapping_and_fp32_scales(batch, page_size):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _make_paged_decode_inputs(
        batch, 6, 64, varied_counts=True, page_size=page_size
    )
    expected = _numpy_paged_reference(host, range(batch * 6))
    actual = csa2(**jax.device_put(host), bq=6)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
    assert np.isfinite(actual).all()


@pytest.mark.tpu_test
@pytest.mark.parametrize("context", [8192, 98304])
@pytest.mark.parametrize("page_stride_pages", [1, 2])
@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.parametrize("batch", [4, 48])
def test_serving_verify_ignores_stale_swa_rows(
    batch, page_size, page_stride_pages, context
):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _serving_verify_inputs(
        batch, page_size, context, page_size * page_stride_pages
    )
    expected = _numpy_paged_reference(host, range(batch * 6))
    assert np.isfinite(expected).all()
    actual = np.asarray(csa2(**jax.device_put(host), bq=6), np.float32)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("batch", [8, 48])
def test_swa_only_matches_reference(batch):
    """main_kv=None is attention over the SWA window alone (compress ratio 0)."""
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _make_paged_decode_inputs(batch, 6, 64, varied_counts=False)
    host["main_lengths"] = np.zeros_like(host["main_lengths"])
    inputs = dict(host, main_kv=None, main_kv_scale=None)
    del inputs["main_lengths"]
    expected = _numpy_paged_reference(host, range(batch * 6))
    actual = csa2(**jax.device_put(inputs), bq=6, compress_ratio=0)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("page_size", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("banked", [False, True])
def test_row_packed_swa_matches_native(page_size, banked):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _serving_verify_inputs(2, page_size, 8192, page_size * 2)
    expected = _numpy_paged_reference(host, range(12))
    pages = host["swa_kv"].shape[0]
    words = host["swa_kv"].view(np.uint16).astype(np.uint32)
    packed = (words[:, 0::2] | (words[:, 1::2] << 16)).view(np.int32)
    packed = packed.reshape(pages, 2 * page_size, 128)
    inputs = jax.device_put(host)
    packed = jax.device_put(packed)
    if banked:
        cut = packed.shape[0] // 2
        inputs["swa_kv"] = (inputs["swa_kv"][:cut], inputs["swa_kv"][cut:])
        packed = (packed[:cut], packed[cut:])
    native = csa2(**inputs, bq=6)
    actual = csa2(**dict(inputs, swa_kv=packed), bq=6)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, native)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
def test_published_word_pool_attention(banked):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU and SparseCore operations require TPU")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("Word pool publication requires TPU SparseCore")
    page_size = 32
    host = _serving_verify_inputs(2, page_size, 8192, page_size * 2)
    expected = _numpy_paged_reference(host, range(12))
    values = host.pop("swa_kv").reshape(-1, 512)
    records = np.arange(values.shape[0], dtype=np.int32)
    raw = jnp.zeros((16384, 128), jnp.int32)
    if banked:
        cut = values.shape[0] // (2 * page_size) * (2 * page_size)
        raw = (raw[:cut], raw[cut:])

    def publish_attend(raw, records, values, inputs):
        raw = write_swa_word_pool(raw, records, values, page_size=page_size)
        output = csa2(**inputs, swa_kv=swa_word_pages(raw, page_size), bq=6)
        return raw, output

    inputs = jax.device_put(host)
    records, values = jax.device_put((records, values))
    compiled = (
        jax.jit(publish_attend, donate_argnums=(0,))
        .lower(raw, records, values, inputs)
        .compile()
    )
    memory = compiled.memory_analysis()
    pool_bytes = sum(x.nbytes for x in jax.tree.leaves(raw))
    assert memory.alias_size_in_bytes == pool_bytes
    assert memory.temp_size_in_bytes < pool_bytes
    _, actual = compiled(raw, records, values, inputs)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [6, 7])
@pytest.mark.parametrize("heads", [16, 64])
def test_decode_reuses_executable_across_request_boundaries(num_tokens, heads):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    batch, page_size = 4, 64
    host = _make_paged_decode_inputs(batch, num_tokens, heads, page_size=page_size)
    inputs = jax.device_put(host)
    executable = jax.jit(lambda data: csa2(**data, bq=6)).lower(inputs).compile()
    for case in ("uniform", "ragged", "empty", "padding"):
        starts = np.arange(batch + 1, dtype=np.int32) * num_tokens
        if case == "ragged":
            starts[1] += 1
        elif case == "empty":
            starts[1] = 0
        elif case == "padding":
            starts[-1] -= 2
        positions = host["positions"].copy()
        for request in range(batch):
            begin, end = starts[request : request + 2]
            first = 2048 + (request * 31) % page_size
            positions[begin:end] = first + np.arange(end - begin, dtype=np.int32)
        data = dict(host, starts=starts, positions=positions)
        expected = np.zeros(host["q"].shape, np.float32)
        expected[: starts[-1]] = _numpy_paged_reference(data, range(starts[-1]))
        actual = np.asarray(executable(jax.device_put(data)), np.float32)
        np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
        np.testing.assert_array_equal(actual[starts[-1] :], 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "bq,banked,non_causal,heads,page_size",
    [
        (6, False, False, 8, 64),
        (16, True, True, 8, 64),
        (16, True, False, 128, 64),
        (6, False, False, 64, 32),
        (16, False, False, 64, 32),
        (16, False, True, 64, 32),
        (6, True, True, 128, 32),
    ],
)
def test_prefill_visibility_and_tail_rows(bq, banked, non_causal, heads, page_size):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    args, kwargs = _prefill_inputs(banked, non_causal, heads, page_size)
    actual = csa2(*args, **kwargs, bq=bq)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        _numpy_prefill_reference(args, kwargs),
        atol=3e-3,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(actual[25:], 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("non_causal", [False, True])
@pytest.mark.parametrize("valid_tokens", [0, 17])
def test_single_request_direct_output_preserves_padding_tpu(non_causal, valid_tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    args, kwargs = _single_request_padded_inputs(non_causal, valid_tokens)
    actual = csa2(*args, **kwargs, bq=16)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        _numpy_prefill_reference(args, kwargs),
        atol=3e-3,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(actual[valid_tokens:], 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [8, 16, 24, 32, 40, 48, 56, 64, 72])
def test_prefill_carry_pipeline_short_batches(tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    args, kwargs = _prefill_inputs()
    q, words, scales, swa, _, _, sink, rope = args
    args = (
        jnp.resize(q, (tokens, 8, 512)),
        jnp.resize(words, (tokens, 512, 128)),
        jnp.resize(scales, (tokens, 512)),
        jnp.nan_to_num(swa),
        jnp.array([0, tokens], jnp.int32),
        jnp.arange(120, 120 + tokens, dtype=jnp.int32),
        sink,
        jnp.resize(rope, (tokens, 2, 128)),
    )
    kwargs = dict(
        swa_metadata=kwargs["swa_metadata"][1:2],
        main_lengths=jnp.resize(kwargs["main_lengths"], (tokens,)),
    )
    actual = csa2(*args, **kwargs, bq=8)
    expected = prefill_reference(*args, **kwargs)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("ragged", [False, True])
def test_prefill_streams_metadata_larger_than_vmem(ragged):
    if jax.default_backend() != "tpu":
        pytest.skip("VMEM residency and async DMA require TPU")
    metadata_per_token = (512 + 2 * 128) * jnp.dtype(jnp.float32).itemsize
    tokens = (
        pltpu.get_tpu_info().vmem_capacity_bytes // metadata_per_token // 8 + 1
    ) * 8
    rng = np.random.default_rng(71)
    q = jnp.asarray(rng.normal(size=(tokens, 8, 512)) * 0.2, jnp.bfloat16)
    base_words, base_scales = encode_csa2_kv(
        jnp.asarray(rng.normal(size=(64 * 512, 512)) * 0.2, jnp.bfloat16)
    )
    base_words = base_words.reshape(64, 512, 128)
    base_scales = base_scales.reshape(64, 512)
    idx = jnp.arange(tokens) % 64
    words = base_words[idx]
    scales = base_scales[idx] * (
        0.5 + 0.5 * (jnp.arange(tokens, dtype=jnp.float32) / tokens)[:, None]
    )
    lengths = jnp.resize(jnp.array([0, 17, 128, 512], jnp.int32), (tokens,))
    swa = jnp.asarray(rng.normal(size=(2, 64, 512)) * 0.2, jnp.bfloat16).at[0].set(0)
    metadata = jnp.concatenate(
        (jnp.zeros((1, 2), jnp.int32), jnp.ones((1, (tokens + 256) // 64), jnp.int32)),
        1,
    )
    starts = jnp.array([0, 9, tokens - 5] if ragged else [0, tokens], jnp.int32)
    metadata = jnp.repeat(metadata, starts.shape[0] - 1, axis=0)
    positions = jnp.arange(127, 127 + tokens, dtype=jnp.int32)
    sink = jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float32)
    angles = jnp.repeat(
        jnp.asarray(rng.normal(size=(tokens, 64)) * 0.3, jnp.float32), 2, axis=-1
    )
    rope = jnp.stack(
        (jnp.cos(angles), jnp.sin(angles) * jnp.tile(jnp.array([1.0, -1.0]), 64)),
        axis=1,
    )
    output = csa2(
        q,
        words,
        scales,
        swa,
        starts,
        positions,
        sink,
        rope,
        swa_metadata=metadata,
        main_lengths=lengths,
        bq=8,
    )
    valid_end = int(starts[-1])
    if ragged:
        np.testing.assert_array_equal(output[valid_end:], 0)
    sample = np.asarray(
        [0, 7, 8, 9, 15, tokens // 2, valid_end - 9, valid_end - 1], dtype=np.int32
    )
    sample_idx = jnp.asarray(sample)
    starts_np = np.asarray(starts)
    sample_seqs = np.searchsorted(starts_np, sample, side="right") - 1
    host = dict(
        q=np.asarray(q[sample_idx]),
        main_kv=np.asarray(words[sample_idx]),
        main_kv_scale=np.asarray(scales[sample_idx]),
        swa_kv=np.asarray(swa),
        starts=starts_np,
        positions=np.asarray(positions[sample_idx]),
        sink=np.asarray(sink),
        rope_cache=np.asarray(rope[sample_idx]),
        swa_metadata=np.asarray(metadata),
        main_lengths=np.asarray(lengths[sample_idx]),
    )
    expected = _numpy_paged_reference(host, range(len(sample)), seq_ids=sample_seqs)
    np.testing.assert_allclose(
        np.asarray(output[sample_idx], np.float32),
        expected,
        atol=3e-3,
        rtol=3e-2,
    )
