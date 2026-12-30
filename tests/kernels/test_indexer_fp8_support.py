# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata-only checks for sorted FP8 preparation eligibility."""

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import prepare


def descriptors(tokens=288, width=128, key_dtype=jnp.bfloat16, num_banks=2):
    banks = (jax.ShapeDtypeStruct((512, 128), jnp.int32),) * num_banks
    records = jax.ShapeDtypeStruct((tokens,), jnp.int32)
    keys = jax.ShapeDtypeStruct((tokens, width), key_dtype)
    return banks, records, keys


@pytest.mark.parametrize("num_banks", [1, 2])
@pytest.mark.parametrize("page", [128, 256])
@pytest.mark.parametrize("tokens", [16, 32, 64, 128, 256, 288, 384, 512])
def test_verified_shapes_supported(monkeypatch, tokens, page, num_banks):
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    assert prepare.supports_sorted_fp8(*descriptors(tokens, num_banks=num_banks), page)


@pytest.mark.parametrize("tokens", [0, 1, 15, 48, 127, 129, 255, 287, 289, 513, 1024])
def test_unverified_shapes_fallback(monkeypatch, tokens):
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    assert not prepare.supports_sorted_fp8(*descriptors(tokens), 256)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_non_tpu_fallback(monkeypatch, backend):
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    assert not prepare.supports_sorted_fp8(*descriptors(), 256)


@pytest.mark.parametrize(
    "change", ["width", "dtype", "records", "page", "banks", "bank_dtype"]
)
def test_layout_contract_fallback(monkeypatch, change):
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    banks, records, keys = descriptors()
    page = 256
    if change == "width":
        keys = jax.ShapeDtypeStruct((288, 64), jnp.bfloat16)
    elif change == "dtype":
        keys = jax.ShapeDtypeStruct((288, 128), jnp.float32)
    elif change == "records":
        records = jax.ShapeDtypeStruct((287,), jnp.int32)
    elif change == "page":
        page = 64
    elif change == "banks":
        banks = banks + banks[:1]
    elif change == "bank_dtype":
        banks = (jax.ShapeDtypeStruct((512, 128), jnp.float32),) * 2
    assert not prepare.supports_sorted_fp8(banks, records, keys, page)


@pytest.mark.parametrize("num_banks", [1, 2])
@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize(
    ("tokens", "invalid"), [(16, True), (64, True), (128, False), (288, True)]
)
def test_sorted_write_matches_native(
    monkeypatch, page_size, tokens, invalid, num_banks
):
    """The fused writer (interpreted) is bitwise the native writer."""
    import functools

    import numpy as np
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import cache

    monkeypatch.setattr(
        prepare.pl, "pallas_call", functools.partial(pl.pallas_call, interpret=True)
    )
    write = cache._write_sorted_packed_pages
    monkeypatch.setattr(
        cache,
        "_write_sorted_packed_pages",
        lambda *a, **k: write(*a, **{**k, "interpret": True}),
    )
    monkeypatch.setattr(cache, "supports_sorted_fp8", lambda *a: True)
    rng = np.random.default_rng(page_size + tokens)
    rows = (33 * page_size + 127) // 128
    pages, stride, offset = 8, rows + 1, 3
    split = offset + 4 * stride
    sizes = (split, offset + pages * stride + 5 - split)
    banks = tuple(
        jnp.asarray(rng.integers(-(2**31), 2**31, (n, 128)).astype(np.int32))
        for n in (sizes if num_banks == 2 else (sum(sizes),))
    )
    layout = cache.PackedFP8Layout(pages, stride, offset, page_size)
    records = rng.choice(pages * page_size, tokens, replace=False)
    if invalid:
        records[: tokens // 4] = -1
    records = jnp.asarray(records, jnp.int32)
    keys = jnp.asarray(rng.standard_normal((tokens, 128)), jnp.bfloat16)
    native = cache._write_fp8_records_native(banks, records, keys, layout)
    fused = cache.write_fp8_records(banks, records, keys, layout)
    for got, want in zip(fused, native):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("page_size,num_banks", [(128, 1), (256, 2)])
def test_write_packed_pages_coalesced_runs(monkeypatch, page_size, num_banks, planned):
    """Empty, all-invalid, skewed, multi-run, and multi-batch writes match reference,
    through the record-walking writer and (planned) the page-run writer."""
    import numpy as np

    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import cache

    if planned:
        monkeypatch.setattr(cache, "_PLANNED_WRITE_RECORDS", 1)
    rng = np.random.default_rng(43 + page_size + num_banks)
    # > PACKED_FP8_WRITE_BATCH (128) distinct pages to exercise grid steps pid > 0.
    pages = 160
    slots = pages * page_size
    stride = (cache.PAGE_ROWS * page_size + 127) // 128 + 1
    offset = 2
    total_rows = offset + pages * stride + 4
    half = offset + (pages // 2) * stride
    bank_sizes = (total_rows,) if num_banks == 1 else (half, total_rows - half)
    prior = tuple(
        jnp.asarray(rng.integers(-(2**31), 2**31, (n, 128), dtype=np.int32))
        for n in bank_sizes
    )
    layout = cache.PackedFP8Layout(pages, stride, offset, page_size)

    multi_run = np.r_[0:3, 17, max(page_size - 8, 20) : page_size]
    extra_pages = np.arange(4, pages)
    records = np.concatenate(
        [
            np.arange(0, page_size),
            page_size + np.arange(5, page_size - 7),
            2 * page_size + multi_run,
            3 * page_size + np.arange(min(64, page_size)),
            extra_pages * page_size + (extra_pages % page_size),
            extra_pages[::2] * page_size + ((extra_pages[::2] + 1) % page_size),
            np.array([-1, slots, -1]),
        ]
    ).astype(np.int32)
    records = jnp.asarray(records[rng.permutation(records.size)])
    keys = jnp.asarray(rng.standard_normal((records.size, 128)), jnp.bfloat16)

    cases = [
        (jnp.empty((0,), jnp.int32), jnp.empty((0, 128), jnp.bfloat16)),
        (jnp.array([-1, slots, -1], jnp.int32), keys[:3]),
        (records[:40], keys[:40]),
        (records, keys),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(jax, "default_backend", lambda: "cpu")
        expected = [
            cache._write_fp8_records_native(prior, rec, k, layout) for rec, k in cases
        ]
    if jax.default_backend() != "tpu":
        for name in ("_write_sorted_packed_pages", "_write_page_runs"):
            write = getattr(cache, name)
            monkeypatch.setattr(
                cache,
                name,
                lambda *a, write=write, **k: write(*a, **{**k, "interpret": True}),
            )
        monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    for (rec, k), want_banks in zip(cases, expected):
        got_banks = cache._write_fp8_records_native(prior, rec, k, layout)
        for got, want in zip(got_banks, want_banks):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
