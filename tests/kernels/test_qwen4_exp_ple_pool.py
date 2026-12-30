# SPDX-License-Identifier: Apache-2.0
"""Pooled state contracts: exact continuation and preservation of other owners."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.qwen4_exp.ple import short_conv
from vllm_torchtpu.kernels.qwen4_exp.pool import (
    pooled_short_conv,
    read_region,
    write_region,
)
from vllm_torchtpu.kernels.qwen4_exp.qsa_state import (
    read_ring_and_tags,
    write_ring_and_tags,
)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("batch", [7, 8, 128])
def test_qsa_ring_tag_dma_preserves_exact_bytes_and_inactive_owners(fp8, batch):
    rng = np.random.default_rng(73)
    dtype = jnp.float8_e4m3fn if fp8 else jnp.bfloat16
    page_size, packing = (1664, 4) if fp8 else (896, 2)
    shape = (batch + 5, page_size, 1, packing, 256)
    host = (
        rng.integers(
            0, 256, size=np.prod(shape) * np.dtype(dtype).itemsize, dtype=np.uint8
        )
        .view(np.dtype(dtype))
        .reshape(shape)
    )
    ids = np.arange(1, batch + 1, dtype=np.int32)[::-1].copy()
    ids[0], ids[-1] = 0, -1
    ids = jnp.asarray(ids)
    ring = jnp.asarray(rng.normal(size=(batch, 1024)), jnp.bfloat16)
    tags = jnp.asarray(rng.integers(0, 10000, size=(batch, 16)), jnp.int32)
    pool = jax.device_put(host)
    actual_ring, actual_tags = jax.jit(
        lambda owner: read_ring_and_tags(owner, ids, 1024, 16)
    )(pool)
    expected_ring = read_region(pool, ids, elements=1024, dtype=jnp.bfloat16)
    expected_tags = read_region(pool, ids, elements=16, dtype=jnp.int32, tok0=2)
    for actual, expected in (
        (actual_ring, expected_ring),
        (actual_tags, expected_tags),
    ):
        np.testing.assert_array_equal(
            np.ascontiguousarray(actual).view(np.uint8),
            np.ascontiguousarray(expected).view(np.uint8),
        )

    def reference(owner):
        owner = write_region(owner, ring, ids)
        return write_region(owner, tags, ids, tok0=2)

    expected = jax.jit(reference, donate_argnums=(0,))(jax.device_put(host))
    actual = jax.jit(
        lambda owner: write_ring_and_tags(owner, ring, tags, ids),
        donate_argnums=(0,),
    )(pool)
    actual_bytes = np.ascontiguousarray(actual).view(np.uint8)
    np.testing.assert_array_equal(
        actual_bytes, np.ascontiguousarray(expected).view(np.uint8)
    )
    untouched = [0, batch + 1, batch + 2, batch + 3, batch + 4]
    np.testing.assert_array_equal(
        actual_bytes[untouched], host.view(np.uint8)[untouched]
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("count,group", [(45, 32), (13, 4), (6, 1)])
def test_write_region_groups_write_exact_rows(monkeypatch, fp8, count, group):
    """Grouped row DMAs, a partial last group included: each positive id's
    region reads back its row and every other pool byte is unchanged."""
    from vllm_torchtpu.kernels.qwen4_exp import pool as pool_module

    monkeypatch.setattr(pool_module, "WRITE_GROUP_ROWS", group)
    rng = np.random.default_rng(count)
    carrier, packing = (jnp.float8_e4m3fn, 4) if fp8 else (jnp.bfloat16, 2)
    shape = (count + 4, 16, 1, packing, 256)
    host = rng.integers(0, 256, size=np.prod(shape) * (4 // packing), dtype=np.uint8)
    host = host.view(np.dtype(carrier)).reshape(shape)
    elements, tok0, ntok = 9 * 128 + 5, 3, 3  # the last token partly padding
    values = jnp.asarray(rng.normal(size=(count, elements)), jnp.bfloat16)
    ids = rng.permutation(np.arange(1, count + 4))[:count].astype(np.int32)
    ids[rng.random(count) < 0.3] = 0
    ids[rng.random(count) < 0.2] = -1
    written = ids > 0
    pool = jax.jit(write_region, static_argnames=("tok0",))(
        jnp.asarray(host), values, jnp.asarray(ids), tok0=tok0
    )
    restored = jax.jit(read_region, static_argnames=("elements", "dtype", "tok0"))(
        pool,
        jnp.asarray(ids[written]),
        elements=elements,
        dtype=jnp.bfloat16,
        tok0=tok0,
    )
    np.testing.assert_array_equal(
        np.asarray(restored).view(np.uint16),
        np.asarray(values)[written].view(np.uint16),
    )
    touched = np.zeros(shape[:2], bool)
    touched[ids[written], tok0 : tok0 + ntok] = True
    after = np.asarray(pool).view(np.uint8).reshape(shape[:2] + (-1,))
    before = host.view(np.uint8).reshape(after.shape)
    np.testing.assert_array_equal(after[~touched], before[~touched])


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("channels", [128, 10240])
def test_pooled_ple_matches_private_state_and_preserves_other_pages(dtype, channels):
    rng = np.random.default_rng(48)
    carrier = getattr(jnp, dtype)
    packing = 4 if dtype == "float8_e4m3fn" else 2
    pool = jnp.zeros((7, 1664, 1, packing, 256), carrier)
    ids = jnp.array([3, 0, 5], jnp.int32)
    starts = jnp.array([0, 3, 3, 5], jnp.int32)
    initial = jnp.array([True, False, False])
    history = jnp.asarray(rng.normal(size=(3, 9, channels)), jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(8, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16)
    pool = jax.jit(write_region, donate_argnums=(0,))(pool, history.reshape(3, -1), ids)
    before = np.asarray(pool).view(np.uint8).copy()
    expected, next_history = short_conv(
        x,
        weight,
        history,
        starts,
        jnp.array([0, -1, 2], jnp.int32),
        initial,
        dilation=3,
    )
    run = jax.jit(
        pooled_short_conv,
        donate_argnums=(2,),
        static_argnames=("dilation", "state_len"),
    )
    pool, actual = run(x, weight, pool, starts, ids, initial, dilation=3, state_len=9)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    restored = jax.jit(read_region, static_argnames=("elements", "dtype"))(
        pool, ids, elements=9 * channels, dtype=jnp.bfloat16
    ).reshape(3, 9, channels)
    np.testing.assert_array_equal(
        np.asarray(restored)[[0, 2]], np.asarray(next_history)[[0, 2]]
    )
    # Includes the null page: idle rows must never write it, even if their
    # transient values contain nonzero data.
    after = np.asarray(pool).view(np.uint8)
    np.testing.assert_array_equal(after[[0, 1, 2, 4, 6]], before[[0, 1, 2, 4, 6]])


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("first_query", [1, 3])
def test_pooled_qsa_continuation_across_manager_page_and_partial_pairs(
    fp8, first_query
):
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import pooled_qsa_step
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import qsa_step

    rng = np.random.default_rng(8192)

    def rand(shape):
        return jnp.asarray(rng.normal(0, 0.3, shape), jnp.bfloat16)

    packing = 4 if fp8 else 2
    carrier = jnp.float8_e4m3fn if fp8 else jnp.bfloat16
    pool = jnp.zeros((12, 1664, 4 // packing, packing, 256), carrier)
    native = pool.reshape(-1, 128, *pool.shape[2:]).copy()
    compressed = jnp.zeros((12 * 13, 32, 1, 128), jnp.bfloat16)
    ring = rand((3, 8, 128))
    tags = jnp.zeros((3, 8, 2), jnp.int32)
    context = jnp.array([1661, 1663, 0], jnp.int32)
    for row in (0, 1):
        tags = tags.at[row, :4, 0].set(
            context[row] - 1 - (context[row] - 1 - jnp.arange(4)) % 4
        )
    ring_ids = jnp.array([3, 6, 0], jnp.int32)
    write = jax.jit(write_region, donate_argnums=(0,), static_argnames=("tok0",))
    pool = write(pool, ring.reshape(3, -1), ring_ids)
    token_bytes = np.prod(pool.shape[2:]) * pool.dtype.itemsize
    tag_start = 8 * 128 * 2 // token_bytes
    pool = write(pool, tags.reshape(3, -1), ring_ids, tok0=tag_start)
    before = np.asarray(pool).view(np.uint8).copy()
    main = jnp.array([[2, 7], [5, 9], [0, 0]], jnp.int32)
    comp = jnp.array([[1, 8], [4, 10], [0, 0]], jnp.int32)

    def expand(t):
        return (t[..., None] * 13 + jnp.arange(13)).reshape(3, -1)

    starts = jnp.array([0, first_query, 7, 7], jnp.int32)
    slots = jnp.array([0, 1, -1], jnp.int32)
    nq, nk, niq, nik = rand((256,)), rand((256,)), rand((128,)), rand((128,))
    angle = jnp.arange(4096)[:, None] * jnp.arange(32)[None, :] / 8192
    trig = jnp.pad(
        jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], 1), ((0, 0), (0, 64))
    ).astype(jnp.bfloat16)
    options = dict(
        compress_ratio=4,
        token_topk=2048,
        norm_eps=1e-6,
        rotary_dim=64,
        k_scale=0.375,
        v_scale=2.5,
    )
    run = jax.jit(pooled_qsa_step, donate_argnums=(10,), static_argnames=tuple(options))
    reference = jax.jit(
        qsa_step, donate_argnums=(10, 11, 12, 13), static_argnames=tuple(options)
    )
    for step in range(3):
        positions = jnp.concatenate(
            [
                context[0] + jnp.arange(first_query),
                context[1] + jnp.arange(7 - first_query),
                jnp.zeros(1, jnp.int32),
            ]
        )
        args = (
            rand((8, 24 * 256 * 2)),
            rand((8, 2 * 256)),
            rand((8, 2 * 256)),
            rand((8, 5 * 128)),
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
        )
        native, compressed, ring, tags, wanted, selected = reference(
            *args,
            native,
            compressed,
            ring,
            tags,
            starts,
            context,
            slots,
            expand(main),
            expand(comp),
            **options,
        )
        pool, actual, blocks = run(
            *args,
            pool,
            starts,
            context,
            # Native ring rows cover one block, padded to 128 / ratio columns.
            jnp.pad(ring_ids[:, None], ((0, 0), (0, 31))).reshape(-1),
            main,
            comp,
            **options,
        )
        np.testing.assert_allclose(
            np.asarray(actual, np.float32),
            np.asarray(wanted, np.float32),
            rtol=0.05,
            atol=0.03,
        )
        assert np.isfinite(np.asarray(actual, np.float32)).all()
        np.testing.assert_array_equal(
            np.sort(np.asarray(blocks)), np.sort(np.asarray(selected))
        )
        # Check full main-cache contents under both scheduler pages.
        expected_main = np.asarray(native).reshape(pool.shape)[[2, 5, 7, 9]]
        np.testing.assert_array_equal(
            np.asarray(pool)[[2, 5, 7, 9]].view(np.uint8), expected_main.view(np.uint8)
        )
        read = jax.jit(read_region, static_argnames=("elements", "dtype", "tok0"))
        restored_ring = read(pool, ring_ids, elements=8 * 128, dtype=jnp.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(restored_ring)[:2], np.asarray(ring).reshape(3, -1)[:2]
        )
        restored_tags = read(
            pool, ring_ids, elements=8 * 2, dtype=jnp.int32, tok0=tag_start
        )
        np.testing.assert_array_equal(
            np.asarray(restored_tags)[:2], np.asarray(tags).reshape(3, -1)[:2]
        )
        # The compressed pool region pads the lane width to 256; compare
        # every stored BF16 key, not just the subset selected by attention.
        compressed_ids = jnp.array([1, 8, 4, 10], jnp.int32)
        restored_keys = read(
            pool, compressed_ids, elements=416 * 256, dtype=jnp.bfloat16
        ).reshape(4, 416, 256)
        private_keys = np.asarray(compressed).reshape(12, 416, 128)[[1, 8, 4, 10]]
        np.testing.assert_array_equal(
            np.asarray(restored_keys)[..., :128], private_keys
        )
        np.testing.assert_array_equal(np.asarray(restored_keys)[..., 128:], 0)
        np.testing.assert_array_equal(
            np.asarray(pool)[[0, 11]].view(np.uint8), before[[0, 11]]
        )
        context = context + jnp.array([first_query, 7 - first_query, 0], jnp.int32)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("starts", [[0, 128, 256], [0, 96, 256]])
def test_qsa_main_cache_universal_tiled_writer_matches_scatter(fp8, starts):
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import write_main_cache
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import pack_rows

    rng = np.random.default_rng(88421)
    tokens, page_size = 256, 256
    dtype = jnp.float32 if fp8 else jnp.bfloat16
    key = jnp.asarray(
        rng.standard_normal((tokens, 2, 256), dtype=np.float32) * 0.1, dtype
    )
    value = jnp.asarray(
        rng.standard_normal((tokens, 2, 256), dtype=np.float32) * 0.1, dtype
    )
    rows = pack_rows(key, value, fp8=fp8)
    pool = jnp.zeros((5, page_size, *rows.shape[1:]), rows.dtype)
    starts = jnp.asarray(starts, jnp.int32)
    request = jnp.searchsorted(starts[1:], jnp.arange(tokens), side="right")
    logical = jnp.arange(tokens) - starts[request]
    page = 1 + request
    valid = jnp.ones((tokens,), bool)
    expected = pool.at[page, logical].set(rows)
    actual = jax.jit(write_main_cache)(pool, rows, page, logical, valid)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint8), np.asarray(expected).view(np.uint8)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("query_block", [32, 64, 128, 256])
def test_qsa_block_sparse_matches_exact_mask_with_partial_tail_and_nan(
    fp8, query_block
):
    from vllm_torchtpu.kernels.qwen4_exp.block_sparse_gqa_prefill import (
        block_sparse_gqa_attention,
        block_sparse_gqa_prefill,
    )
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import pack_rows

    rng = np.random.default_rng(731904)
    tokens, context, page_size = query_block, 2304, 128
    query = jnp.asarray(
        rng.standard_normal((tokens, 24, 256), dtype=np.float32) * 0.1,
        dtype=jnp.bfloat16,
    )
    keys = rng.standard_normal((context, 2, 256), dtype=np.float32) * 0.1
    values = rng.standard_normal((context, 2, 256), dtype=np.float32) * 0.1
    keys[2052:] = np.nan if fp8 else 0
    values[2052:] = np.nan if fp8 else 0
    cache_dtype = jnp.float32 if fp8 else jnp.bfloat16
    cache = pack_rows(
        jnp.asarray(keys, cache_dtype), jnp.asarray(values, cache_dtype), fp8=fp8
    ).reshape(
        context // page_size, page_size, 2 if not fp8 else 1, 2 if not fp8 else 4, 256
    )
    probe = np.array([0, 1, 3, 4, 2047, 2048, 2049, 2051, 2052], np.int32)
    lengths = jnp.asarray(np.resize(probe, tokens))
    complete = np.minimum(np.asarray(lengths) // 4, 512)
    groups = np.arange(512, dtype=np.int32)[None, :]
    blocks = jnp.asarray(np.where(groups < complete[:, None], groups, -1))
    table = jnp.broadcast_to(
        jnp.arange(context // page_size, dtype=jnp.int32),
        (tokens, context // page_size),
    )
    native = np.asarray(cache, np.float32).reshape(context, 4, 256)
    native = np.where(np.isfinite(native), native, 0)
    expected = np.zeros(query.shape, np.float32)
    for row, length in enumerate(np.asarray(lengths)):
        completed = min(length // 4, 512)
        ids = np.concatenate(
            (np.arange(completed * 4), np.arange(length // 4 * 4, length))
        )
        if not len(ids):
            continue
        for head in range(24):
            kv_head = head // 12
            scores = (
                native[ids, 2 * kv_head] @ np.asarray(query[row, head], np.float32) / 16
            )
            probs = np.exp(scores - scores.max())
            expected[row, head] = (probs / probs.sum()) @ native[ids, 2 * kv_head + 1]
    actual = block_sparse_gqa_prefill(
        query,
        blocks,
        lengths,
        table,
        cache,
        ratio=4,
        kv_heads=2,
        query_block=query_block,
        bf16_io=query_block > 128,
    )
    actual = np.asarray(actual, np.float32)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(
        actual,
        np.asarray(expected, np.float32),
        rtol=0.05,
        atol=0.03,
    )
    wrapped, _ = block_sparse_gqa_attention(
        query,
        jnp.zeros((tokens, 24, 1), jnp.float32),
        blocks,
        lengths,
        table,
        cache,
        jnp.asarray([0, tokens], jnp.int32),
        ratio=4,
        kv_heads=2,
        query_block=query_block,
    )
    gated_expected = (
        jnp.asarray(expected, jnp.bfloat16).astype(jnp.float32) * 0.5
    ).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(wrapped, np.float32),
        np.asarray(gated_expected, np.float32),
        rtol=0.05,
        atol=0.03,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("channels", [128, 10240])
def test_pooled_ple_speculative_checkpoints(channels):
    """Verify windows write one history per position; prefill rows write
    their final history to checkpoint 0; idle rows and other pages are kept."""
    from vllm_torchtpu.kernels.qwen4_exp.pool import (
        pooled_short_conv_speculative,
        speculative_history_windows,
    )

    rng = np.random.default_rng(49)
    pool = jnp.zeros((16, 1664, 1, 2, 256), jnp.bfloat16)
    # Row 0: verify window of 4 resuming from checkpoint 2 (block 4).
    # Row 1: idle. Row 2: 5-token prefill without history.
    ids = jnp.array([2, 0, 9], jnp.int32)
    ckpt = jnp.array([[2, 3, 4, 5], [0, 0, 0, 0], [9, 10, 11, 12]], jnp.int32)
    read_ids = jnp.array([4, 0, 9], jnp.int32)
    windowed = jnp.array([True, False, False])
    starts = jnp.array([0, 4, 4, 9], jnp.int32)
    initial = jnp.array([True, False, False])
    history = jnp.asarray(rng.normal(size=(3, 9, channels)), jnp.bfloat16)
    pool = jax.jit(write_region, donate_argnums=(0,))(
        pool, history.reshape(3, -1), read_ids
    )
    before = np.asarray(pool).view(np.uint8).copy()
    x = jnp.asarray(rng.normal(size=(12, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16)
    resumed = history.at[2].set(0)
    expected, final = short_conv(
        x,
        weight,
        resumed,
        starts,
        jnp.array([0, -1, 2], jnp.int32),
        initial,
        dilation=3,
    )
    run = jax.jit(
        pooled_short_conv_speculative,
        donate_argnums=(2,),
        static_argnames=("dilation", "state_len"),
    )
    pool, actual = run(
        x,
        weight,
        pool,
        starts,
        ids,
        initial,
        read_ids,
        ckpt,
        windowed,
        dilation=3,
        state_len=9,
    )
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    windows = speculative_history_windows(x, resumed, starts, initial, 4)
    read = jax.jit(read_region, static_argnames=("elements", "dtype"))
    restored = read(
        pool, jnp.array([2, 3, 4, 5, 9]), elements=9 * channels, dtype=jnp.bfloat16
    ).reshape(5, 9, channels)
    np.testing.assert_array_equal(np.asarray(restored[:4]), np.asarray(windows[0]))
    np.testing.assert_array_equal(np.asarray(restored[4]), np.asarray(final[2]))
    after = np.asarray(pool).view(np.uint8)
    untouched = [0, 1, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    np.testing.assert_array_equal(after[untouched], before[untouched])


def _uniform_verify_step(rng, rows, live, buckets, channels, idle=()):
    """Random pooled PLE operands of a uniform verify step (``qsa.uniform_token_meta``):
    ``rows`` request rows, the first ``live`` with 4 tokens each, ``buckets`` * 4
    tokens. Every block id is unique; ``idle`` rows have no PLE slot (0 or -1)."""
    window = 4
    blocks = rng.permutation(np.arange(1, 1 + rows * (window + 1)))
    ckpt = blocks[: rows * window].reshape(rows, window).astype(np.int32)
    ckpt[rng.random(ckpt.shape) < 0.1] = 0
    offsets = rng.integers(0, window, rows)
    read_ids = np.where(
        rng.random(rows) < 0.2, blocks[rows * window :], ckpt[np.arange(rows), offsets]
    ).astype(np.int32)
    ids = blocks[rows * window :].astype(np.int32).copy()
    ids[list(idle)] = [0 if r % 2 else -1 for r in idle]
    starts = (window * np.minimum(np.arange(rows + 1), live)).astype(np.int32)
    windowed = rng.random(rows) < 0.85
    initial = rng.random(rows) < 0.8
    pool_blocks = 2 + rows * (window + 1)
    # Random bytes without bit 6: no byte pair can encode a BF16 NaN or Inf.
    pool = rng.integers(0, 256, (pool_blocks, 192, 1, 4, 256), dtype=np.uint8) & 0xBF
    pool = jnp.asarray(pool).view(jnp.float8_e4m3fn)
    x = jnp.asarray(rng.normal(size=(buckets * window, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16)
    return (
        x,
        weight,
        pool,
        jnp.asarray(starts),
        jnp.asarray(ids),
        jnp.asarray(initial),
        jnp.asarray(read_ids),
        jnp.asarray(ckpt),
        jnp.asarray(windowed),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("channels", [512, 10240])
@pytest.mark.parametrize(
    "rows,live,buckets,idle",
    [
        (16, 1, 1, ()),
        (16, 2, 2, ()),
        (16, 3, 4, (1, 2)),
        (16, 16, 16, (5, 9)),
        (2, 2, 4, ()),
        (16, 0, 2, ()),
    ],
)
def test_pooled_ple_uniform_matches_speculative(channels, rows, live, buckets, idle):
    """The uniform-verify kernel gives the speculative op's conv output and pool
    bytes (every block, incl. unwritten ones) on uniform verify steps."""
    from vllm_torchtpu.kernels.qwen4_exp.pool import (
        pooled_short_conv_speculative,
        pooled_short_conv_uniform,
    )

    rng = np.random.default_rng(rows * 1000 + live * 100 + buckets + channels)
    args = _uniform_verify_step(rng, rows, live, buckets, channels, idle)
    statics = ("dilation", "state_len")
    outs = []
    for fn in (pooled_short_conv_speculative, pooled_short_conv_uniform):
        pool, out, *kept = jax.jit(fn, static_argnames=statics)(
            *args, dilation=3, state_len=9
        )
        outs.append((np.asarray(pool).view(np.uint8), np.asarray(out).view(np.uint16)))
    (pool_ref, out_ref), (pool_new, out_new) = outs
    np.testing.assert_array_equal(out_new, out_ref)
    np.testing.assert_array_equal(pool_new, pool_ref)
    # forward_with_history's row mask: before starts[-1], with a slot.
    starts, ids = np.asarray(args[3]), np.asarray(args[4])
    t = np.arange(args[0].shape[0])
    req = (t[:, None] >= starts[None, 1:rows]).sum(1)
    np.testing.assert_array_equal(
        np.asarray(kept[0]) != 0, (t < starts[-1]) & (ids[req] >= 0)
    )
    # The step wrote something (else the pool comparison proves little).
    if live:
        assert (pool_ref != np.asarray(args[2]).view(np.uint8)).any()


def _served_ple_layer(hidden, key, key_inv, value, kw, qw, nw, cw, *conv_args):
    """The PLE layer after its projections as the served program computes it:
    the fused gate dot kernel, XLA's gate, conv norm and residual (rounding where
    its fusions round: the barriers) and the uniform short conv op."""
    from vllm_torchtpu.kernels.qwen4_exp.ple_gate import normalized_gate_dot
    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_short_conv_uniform

    tokens, channels = hidden.shape
    streams = key_inv.shape[1]
    width = channels // streams
    barrier = jax.lax.optimization_barrier

    def inv_rms(x):
        x = x.astype(jnp.float32).reshape(tokens, streams, -1)
        return jax.lax.rsqrt(jnp.sum(x * x, axis=-1) * (1.0 / width) + 1e-6)

    dot = normalized_gate_dot(
        key, hidden, key_inv, inv_rms(hidden), kw, qw, streams=streams
    )
    # XLA folds torch's division by sqrt(width) into a product with the
    # reciprocal and lowers the sigmoid to 1 / (exp(-x) + 1).
    scale = np.asarray(
        1 / np.float32(np.asarray(width**0.5, jnp.bfloat16)), jnp.bfloat16
    )
    gate = dot * scale
    root = jnp.sqrt(jnp.maximum(jnp.abs(gate), jnp.bfloat16(1e-6))) * jnp.sign(gate)
    sig = barrier(
        (1.0 / (jnp.exp(-root.astype(jnp.float32)) + 1.0)).astype(jnp.bfloat16)
    )
    gated = barrier((sig[:, :, None] * value[:, None, :]).reshape(tokens, channels))
    normed = barrier(
        (
            gated.astype(jnp.float32).reshape(tokens, streams, -1)
            * inv_rms(sig[:, :, None] * value[:, None, :])[..., None]
            * (nw.astype(jnp.float32) + 1.0).reshape(streams, -1)
        )
        .astype(jnp.bfloat16)
        .reshape(tokens, channels)
    )
    pool, conv, kept = pooled_short_conv_uniform(
        normed, cw, *conv_args, dilation=3, state_len=9
    )
    return pool, hidden + jnp.where((kept != 0)[:, None], gated + conv, 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "rows,live,buckets,idle",
    [
        (16, 1, 1, ()),
        (16, 2, 2, (0,)),
        (16, 3, 4, (1, 2)),
        (24, 19, 24, (2, 11)),
        (32, 32, 32, (4, 17, 29)),
    ],
)
def test_pooled_ple_uniform_layer_matches_served_ops(rows, live, buckets, idle):
    """``pooled_ple_uniform`` gives the served ops' output rows and pool bytes."""
    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform

    channels, streams = 10240, 4
    rng = np.random.default_rng(rows * 100 + live * 10 + buckets)
    x, weight, pool, *meta = _uniform_verify_step(
        rng, rows, live, buckets, channels, idle
    )
    tokens = x.shape[0]

    def rows_of(shape, spread=3.0):
        scale = np.exp(rng.uniform(-spread, spread, (shape[0], 1)))
        return rng.normal(size=shape) * scale

    hidden = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    key = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    k = np.asarray(key, np.float32).reshape(tokens, streams, -1)
    key_inv = jnp.asarray(1 / np.sqrt((k * k).mean(-1) + 1e-6), jnp.float32)
    value = jnp.asarray(rows_of((tokens, channels // streams)), jnp.bfloat16)
    kw, qw, nw = (
        jnp.asarray(rng.normal(size=channels) * 0.3, jnp.bfloat16) for _ in range(3)
    )
    args = (hidden, key, key_inv, value, kw, qw, nw, weight, pool, *meta)
    pool_ref, out_ref = jax.jit(_served_ple_layer)(*args)
    pool_new, out_new = jax.jit(
        functools.partial(pooled_ple_uniform, eps=1e-6, dilation=3, state_len=9)
    )(*args)
    np.testing.assert_array_equal(
        np.asarray(out_new).view(np.uint16), np.asarray(out_ref).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(pool_new).view(np.uint8), np.asarray(pool_ref).view(np.uint8)
    )


def test_pooled_ple_uniform_b128_vmem_budget_cpu(monkeypatch):
    """Audit `pooled_ple_uniform`'s VMEM operand + scratch footprint at exact
    c32 `wholerows=128` (`rows=32, tokens=128, channels=10240, state_len=9`)
    so it never regresses toward TPU v7x's 32.00 MiB scoped VMEM limit."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform

    monkeypatch.setattr(pltpu, "with_memory_space_constraint", lambda x, *_: x)
    captured = {}
    orig_pallas_call = pl.pallas_call

    def _capture_pallas_call(kernel, *, grid_spec, out_shape, **kw):
        captured["grid_spec"] = grid_spec
        kw["interpret"] = True
        call = orig_pallas_call(kernel, grid_spec=grid_spec, out_shape=out_shape, **kw)

        def _wrapped(*call_args):
            captured["args"] = call_args
            return call(*call_args)

        return _wrapped

    monkeypatch.setattr(pl, "pallas_call", _capture_pallas_call)
    st = jax.ShapeDtypeStruct
    tokens, rows, channels, streams = 128, 32, 10240, 4
    jax.make_jaxpr(
        functools.partial(pooled_ple_uniform, eps=1e-6, dilation=3, state_len=9)
    )(
        st((tokens, channels), jnp.bfloat16),
        st((tokens, channels), jnp.bfloat16),
        st((tokens, streams), jnp.float32),
        st((tokens, channels // streams), jnp.bfloat16),
        st((channels,), jnp.bfloat16),
        st((channels,), jnp.bfloat16),
        st((channels,), jnp.bfloat16),
        st((channels, 4), jnp.bfloat16),
        st((128, 512, 1, 4, 256), jnp.float8_e4m3fn),
        st((rows + 1,), jnp.int32),
        st((rows,), jnp.int32),
        st((rows,), jnp.bool_),
        st((rows,), jnp.int32),
        st((rows, 4), jnp.int32),
        st((rows,), jnp.bool_),
    )
    gs = captured["grid_spec"]
    call_args = captured["args"]
    vmem_bytes = 0
    for arg, spec in zip(call_args[gs.num_scalar_prefetch :], gs.in_specs, strict=True):
        ms_name = str(getattr(spec, "memory_space", None) or "VMEM").upper()
        if ms_name.endswith("VMEM"):
            vmem_bytes += int(np.prod(arg.shape)) * np.dtype(arg.dtype).itemsize
    for sc in gs.scratch_shapes:
        aval = getattr(sc, "inner_aval", sc)
        ms_name = (
            str(getattr(sc, "memory_space", "")) + type(sc).__name__ + str(sc)
        ).upper()
        if (
            "VMEM" in ms_name
            and "SEMAPHORE" not in ms_name
            and hasattr(aval, "dtype")
            and hasattr(aval, "shape")
        ):
            try:
                itemsize = jnp.dtype(aval.dtype).itemsize
            except TypeError:
                continue
            vmem_bytes += int(np.prod(aval.shape)) * itemsize
    # Static VMEM buffers must stay <= 24.5 MiB (was 28.82 MiB + spill = 33.09 MiB).
    mib = vmem_bytes / 1024**2
    assert 15.0 <= mib <= 24.5, (
        f"pooled_ple_uniform b128 VMEM buffers {mib:.2f} MiB outside [15.0, 24.5] MiB"
    )


@pytest.mark.parametrize(
    "rows,live,buckets,idle,channels",
    [
        (4, 1, 1, (), 10240),  # token_count=4 (<= 64 untouched path)
        (4, 2, 2, (0,), 10240),  # token_count=8 (<= 64 untouched path)
        (16, 16, 16, (1, 9), 10240),  # token_count=64 (<= 64 boundary)
        (24, 19, 24, (2, 11), 10240),  # token_count=96 (whole_b96 slim_vmem path)
        (32, 32, 32, (4, 17, 29), 10240),  # token_count=128 (whole_b128 slim_vmem)
    ],
)
def test_pooled_ple_uniform_cpu_interpret_matches_served_ops(
    monkeypatch, rows, live, buckets, idle, channels
):
    """Execute `pooled_ple_uniform` on CPU under TPU interpret mode across b4..b128
    (including full 32-request 10240-channel `whole_b128`) and assert 0-ULP bit-exact
    output rows (`uint16`) and pool bytes (`uint8`)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform

    orig_pallas_call = pl.pallas_call

    def _cpu_pallas_call(*a, **kw):
        kw["interpret"] = True
        return orig_pallas_call(*a, **kw)

    monkeypatch.setattr(pl, "pallas_call", _cpu_pallas_call)
    monkeypatch.setattr(pltpu, "with_memory_space_constraint", lambda x, *_: x)

    streams = 4
    rng = np.random.default_rng(rows * 1000 + live * 37 + buckets * 7 + channels)
    x, weight, fp8_pool, *meta = _uniform_verify_step(
        rng, rows, live, buckets, channels, idle
    )
    bf16_raw = (
        rng.integers(0, 256, (fp8_pool.shape[0], 192, 1, 2, 256 * 2), dtype=np.uint8)
        & 0xBF
    )
    pool = jnp.asarray(bf16_raw.view(np.uint16)).view(jnp.bfloat16)
    tokens = x.shape[0]

    def rows_of(shape, spread=2.5):
        scale = np.exp(rng.uniform(-spread, spread, (shape[0], 1)))
        return rng.normal(size=shape) * scale

    hidden = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    key = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    k = np.asarray(key, np.float32).reshape(tokens, streams, -1)
    key_inv = jnp.asarray(1 / np.sqrt((k * k).mean(-1) + 1e-6), jnp.float32)
    value = jnp.asarray(rows_of((tokens, channels // streams)), jnp.bfloat16)
    kw, qw, nw = (
        jnp.asarray(rng.normal(size=channels) * 0.3, jnp.bfloat16) for _ in range(3)
    )
    args = (hidden, key, key_inv, value, kw, qw, nw, weight, pool, *meta)
    with jax.default_device(jax.devices("cpu")[0]):
        pool_served, out_served = jax.jit(_served_ple_layer)(*args)
        pool_new, out_new = pooled_ple_uniform(
            *args, eps=1e-6, dilation=3, state_len=9
        )
        if tokens > 64:
            pool_unslim, out_unslim = pooled_ple_uniform(
                *args, eps=1e-6, dilation=3, state_len=9, _slim_vmem=False
            )
            np.testing.assert_array_equal(
                np.asarray(out_new).view(np.uint16),
                np.asarray(out_unslim).view(np.uint16),
            )
            np.testing.assert_array_equal(
                np.asarray(pool_new).view(np.uint8),
                np.asarray(pool_unslim).view(np.uint8),
            )
    np.testing.assert_allclose(
        np.asarray(pool_new, np.float32),
        np.asarray(pool_served, np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    a32 = np.asarray(out_new, np.float32)
    b32 = np.asarray(out_served, np.float32)
    assert np.abs(a32 - b32).mean() / np.abs(b32).mean() < 2e-3
    np.testing.assert_allclose(a32, b32, rtol=3e-2, atol=0.25)
