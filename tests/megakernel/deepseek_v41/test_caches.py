# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache byte formats against the stock encoders, and synthetic contexts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import caches, numerics
from vllm_torchtpu.megakernel.deepseek_v41.kernels.caches import Geometry

pytestmark = pytest.mark.cpu_test


def _latents(rows, width=512, seed=0):
    values = jax.random.normal(jax.random.PRNGKey(seed), (rows, width)) * 3.0
    return numerics.bf16(values.at[0].set(0.0))


def test_e4m3_rounding_matches_the_cast():
    values = jnp.concatenate(
        (
            jnp.linspace(-460, 460, 200001, dtype=jnp.float32),
            jnp.linspace(-0.02, 0.02, 20001, dtype=jnp.float32),
        )
    )
    expected = jnp.clip(values, -448, 448).astype(jnp.float8_e4m3fn)
    assert np.array_equal(
        np.asarray(numerics.e4m3(values)), np.asarray(expected.astype(jnp.float32))
    )


def test_e2m1_rounding_matches_the_cast():
    values = jnp.linspace(-7, 7, 140001, dtype=jnp.float32)
    expected = jnp.clip(values, -6, 6).astype(jnp.float4_e2m1fn)
    assert np.array_equal(
        np.asarray(numerics.e2m1(values)), np.asarray(expected.astype(jnp.float32))
    )


def test_record_matches_the_stock_encoder():
    from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import encode_csa2_kv

    latent = _latents(64)
    words, scales = caches.encode_record(latent)
    stock_words, stock_scales = encode_csa2_kv(latent)
    assert np.array_equal(np.asarray(words), np.asarray(stock_words))
    assert np.array_equal(np.asarray(scales), np.asarray(stock_scales))
    decoded = caches.record_values(words) * scales[:, None]
    np.testing.assert_allclose(
        np.asarray(decoded),
        np.asarray(latent.astype(jnp.float32)),
        rtol=0.07,
        atol=1e-3,
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_index_pages_match_the_stock_writer(ratio):
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
        PackedFP8Layout,
        _write_fp8_records_native,
        read_fp8_records,
    )

    geometry = Geometry()
    per_page = geometry.records_per_page(ratio)
    pages = jnp.zeros(
        (5, caches.INDEX_FIELDS * geometry.index_parts(ratio), 128), jnp.int32
    )
    records = jnp.asarray(
        [per_page + 3, 2 * per_page - 1, 3 * per_page + 130 % per_page, 4 * per_page]
    )
    keys = numerics.bf16(jax.random.normal(jax.random.PRNGKey(1), (4, 128)))
    ours = caches.write_index_keys(
        pages, records // per_page, records % per_page, caches.encode_index_key(keys)
    )
    layout = PackedFP8Layout(5, page_size=per_page)
    (stock,) = _write_fp8_records_native(
        (pages.reshape(-1, 128),), records, keys, layout
    )
    assert np.array_equal(np.asarray(ours.reshape(-1, 128)), np.asarray(stock))
    fields = caches.read_index_keys(ours, records // per_page, records % per_page)
    values, scale = caches.index_key_values(fields)
    decoded = read_fp8_records((stock,), records, layout)
    assert np.array_equal(
        np.asarray(numerics.bf16(values * scale[:, None])), np.asarray(decoded)
    )


def test_swa_words_match_the_stock_pack():
    from vllm_torchtpu.kernels.mla.paged_swa import _pack_native

    pages = jax.random.randint(
        jax.random.PRNGKey(2), (4, 128, 128), -(2**31), 2**31 - 1
    )
    records = jnp.asarray([64, 65, 130, 191, 200], jnp.int32)
    rows = _latents(5, seed=3)
    ours = caches.write_swa(pages, records, rows)
    ids, words, masks = _pack_native(records, rows, pages.shape[0] * 64, 64)
    flat = np.asarray(pages).reshape(-1, 128).copy()
    for row, word, mask in zip(np.asarray(ids), np.asarray(words), np.asarray(masks)):
        if row >= 0:
            flat[row] = (flat[row] & ~mask) | (word & mask)
    assert np.array_equal(np.asarray(ours).reshape(-1, 128), flat)
    assert np.array_equal(np.asarray(caches.read_swa(ours, records)), np.asarray(rows))
    untouched = jnp.asarray([66, 131, 190, 201])
    assert np.array_equal(
        np.asarray(caches.read_swa(ours, untouched)).view(np.uint16),
        np.asarray(caches.read_swa(pages, untouched)).view(np.uint16),
    )


def test_compressor_matches_the_stock_reference():
    from vllm_torchtpu.kernels.attention_preprocessing import (
        compress_reference as stock,
    )
    from vllm_torchtpu.kernels.attention_preprocessing import qa_rope

    rows = jax.random.normal(jax.random.PRNGKey(4), (16, 1024)) * 2
    previous = jax.random.normal(jax.random.PRNGKey(5), (16, 1024)) * 2
    gamma = numerics.bf16(0.5 + 0.1 * jax.random.normal(jax.random.PRNGKey(6), (512,)))
    ours = caches.compress(rows, previous, gamma, 1e-20)
    expected = stock.pool_norm(
        rows, jnp.zeros(16, bool), previous, jnp.ones(16, bool), gamma, 1e-20, 2
    )
    assert np.array_equal(np.asarray(ours), np.asarray(expected))
    single = caches.compress(rows[:, :512], None, gamma, 1e-20)
    expected = stock.pool_norm(
        rows[:, :512], jnp.zeros(16, bool), None, jnp.ones(16, bool), gamma, 1e-20, 1
    )
    assert np.array_equal(np.asarray(single), np.asarray(expected))
    angles = jax.random.uniform(jax.random.PRNGKey(7), (16, 32)) * 6
    rope_rows = jnp.concatenate((jnp.cos(angles), jnp.sin(angles)), -1)
    words, scales = caches.latent_records(ours, rope_rows)
    stock_words, stock_scales = stock.encode_csa2(
        stock.rotate(ours, rope_rows[:, :32], rope_rows[:, 32:])
    )
    assert np.array_equal(np.asarray(words), np.asarray(stock_words))
    assert np.array_equal(np.asarray(scales), np.asarray(stock_scales))
    assert np.array_equal(
        np.asarray(numerics.native_rms_norm(rows[:, :512], gamma, 1e-20)),
        np.asarray(qa_rope.native_rms_norm(rows[:, :512], gamma[None], 1e-20)),
    )


def _build(cfg, stock, rope, contexts, window_only=True):
    return caches.build_context(
        cfg,
        stock,
        rope,
        contexts,
        seed=3,
        window_only=window_only,
    )


def test_allocation_is_disjoint(cfg, stock, rope):
    contexts = [5, 300]
    context = _build(cfg, stock, rope, contexts)
    swa = np.asarray(context.tables.swa)
    blocks = np.asarray(context.tables.blocks)
    for table in (swa, blocks):
        used = table[table > 0]
        assert len(used) == len(set(used.tolist()))
    assert swa[1, : (300 - cfg.window) // 64].tolist() == [0] * (
        (300 - cfg.window) // 64
    )
    assert (blocks[1, : -(-(300 + cfg.verify_rows) // 256)] > 0).all()


def test_synthetic_context_is_consistent(cfg, stock, rope):
    contexts = [37, 300]
    context = _build(cfg, stock, rope, contexts)
    geometry = Geometry.for_config(cfg)
    key = jax.random.PRNGKey(3)
    for source in cfg.kv_sources:
        ratio = cfg.compress_ratios[source]
        p = f"layers.{source}.attn."
        for b, length in enumerate(contexts):
            rows = caches.compressor_rows(cfg, key, source, b, length)
            groups = length // ratio
            if ratio == 2:
                pairs = rows[: groups * 2].reshape(groups, 2, -1)
                latent = caches.compress(
                    pairs[:, 1],
                    pairs[:, 0],
                    stock[p + "compressor.norm.weight"],
                    cfg.eps,
                )
                ring = context.caches.rings[source][context.tables.ring[b]]
                tail = np.arange(length - geometry.ring_rows, length)
                assert np.array_equal(
                    np.asarray(ring[tail % geometry.ring_rows]), np.asarray(rows[tail])
                )
            else:
                latent = caches.compress(
                    rows, None, stock[p + "compressor.norm.weight"], cfg.eps
                )
            group_rows = rope.compressed[jnp.arange(groups) * ratio]
            words, scales = caches.latent_records(latent, group_rows)
            fields = caches.latent_index_keys(
                latent,
                stock[p + "indexer.wk.weight"],
                stock[p + "indexer.k_norm.weight"],
                cfg.eps,
                group_rows,
            )
            page, column = caches.record_address(
                context.tables.blocks,
                jnp.full((groups,), b),
                jnp.arange(groups),
                geometry.records_per_page(ratio),
            )
            assert np.array_equal(
                np.asarray(context.caches.records[source][page, column]),
                np.asarray(words),
            )
            assert np.array_equal(
                np.asarray(context.caches.record_scales[source][page, column]),
                np.asarray(scales),
            )
            assert np.array_equal(
                np.asarray(
                    caches.read_index_keys(
                        context.caches.index_keys[source], page, column
                    )
                ),
                np.asarray(fields),
            )


def test_window_only_matches_full_build(cfg, stock, rope):
    contexts = [200, 150]
    window = _build(cfg, stock, rope, contexts)
    full = _build(cfg, stock, rope, contexts, window_only=False)
    geometry = Geometry.for_config(cfg)
    for b, length in enumerate(contexts):
        positions = jnp.arange(length - cfg.window, length)
        requests = jnp.full(positions.shape, b)
        for layer in (0, 2, 39):
            rows = [
                caches.read_swa(
                    c.caches.swa[layer],
                    caches.swa_records(geometry, c.tables.swa, requests, positions),
                )
                for c in (window, full)
            ]
            assert np.array_equal(np.asarray(rows[0]), np.asarray(rows[1]))
    for source in cfg.kv_sources:
        assert np.array_equal(
            np.asarray(window.caches.records[source]),
            np.asarray(full.caches.records[source]),
        )
