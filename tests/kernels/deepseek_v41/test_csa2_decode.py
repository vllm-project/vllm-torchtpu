# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check sequence-local tile indexing, page mapping, and decode reuse."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2


@pytest.fixture(scope="module")
def benchmark():
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "long_benchmark", root / "scripts/dsv41_bench/bench_csa2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu_test
def test_long_decode_traces(benchmark):
    host = benchmark.make_inputs(2, 128, 8, varied_counts=True)
    inputs = jax.tree.map(jnp.asarray, host)
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("core",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        traced = jax.make_jaxpr(lambda data: csa2(**data, bq=16))(inputs)
    assert traced.out_avals[0].shape == inputs["q"].shape


def test_long_decode_matches_reference(benchmark):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = benchmark.make_inputs(4, 128, 8, varied_counts=True)
    expected = benchmark.reference(host, range(512))
    actual = csa2(**jax.device_put(host), bq=16)
    output = np.asarray(actual, np.float32)
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.parametrize("batch", [8, 9, 11, 12, 13, 48])
@pytest.mark.parametrize("page_size", [32, 64])
def test_decode_preserves_page_mapping_and_fp32_scales(benchmark, batch, page_size):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = benchmark.make_inputs(batch, 6, 64, varied_counts=True, page_size=page_size)
    expected = benchmark.reference(host, range(batch * 6))
    actual = csa2(**jax.device_put(host), bq=6)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
    assert np.isfinite(actual).all()


def _serving_verify_inputs(benchmark, batch, page_size, context, page_stride):
    """DSpark verify inputs shaped like DP8 serving: 6 queries per request.

    SWA metadata comes from prepare_swa_metadata over a compact block table:
    only each request's live window owns pages, IDs are shuffled across
    requests, older columns hold the null block, and replay starts vary.
    """
    from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import prepare_swa_metadata

    host = benchmark.make_inputs(batch, 6, 64, varied_counts=True)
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
    # Replay requests hide part of the window: none, a partial tail, or all
    # history before the verified tokens.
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
    # Reused pages keep stale rows outside each query's window: older history,
    # rejected drafts, a previous owner. Poison them; no kernel may read them.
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


@pytest.mark.parametrize("context", [8192, 98304])
@pytest.mark.parametrize("page_stride_pages", [1, 2])
@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.parametrize("batch", [4, 48])
def test_serving_verify_ignores_stale_swa_rows(
    benchmark, batch, page_size, page_stride_pages, context
):
    """C384 DSpark verify with non-finite stale rows outside every window.

    Additive -inf score masks alone let a non-finite stale row reach softmax
    and PV; the kernel must zero rows outside [left, right) before QK.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _serving_verify_inputs(
        benchmark, batch, page_size, context, page_size * page_stride_pages
    )
    expected = benchmark.reference(host, range(batch * 6))
    assert np.isfinite(expected).all()
    actual = np.asarray(csa2(**jax.device_put(host), bq=6), np.float32)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


def test_decode_first_request_after_row_zero(benchmark):
    """Rows before starts[0] belong to no request: tile 0 starts at starts[0]."""
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = benchmark.make_inputs(4, 6, 64, varied_counts=True)
    expected = benchmark.reference(host, range(24))
    lead = 3
    shifted = dict(host, starts=host["starts"] + lead)
    rows = ("q", "main_kv", "main_kv_scale", "positions", "rope_cache", "main_lengths")
    for name in rows:
        shifted[name] = np.concatenate((host[name][:lead], host[name]))
    actual = np.asarray(csa2(**jax.device_put(shifted), bq=6), np.float32)
    np.testing.assert_allclose(actual[lead:], expected, atol=3e-3, rtol=3e-2)


@pytest.mark.parametrize(("batch", "rows"), [(9, 3), (16, 2)])
def test_small_call_with_many_tiles_matches_four_tile_groups(
    benchmark, monkeypatch, batch, rows
):
    """At <= _ONE_TILE_LOOP_MAX_TOKENS rows every tile takes the one-tile loop; with
    9+ tiles (short requests) it must give the four-tile groups' bits."""
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    from vllm_torchtpu.kernels.deepseek_v41.csa2 import csa2 as module

    host = benchmark.make_inputs(batch, rows, 64, varied_counts=True)
    assert batch * rows <= module._ONE_TILE_LOOP_MAX_TOKENS
    expected = benchmark.reference(host, range(batch * rows))
    actual = np.asarray(csa2(**jax.device_put(host), bq=6), np.float32)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
    monkeypatch.setattr(module, "_ONE_TILE_LOOP_MAX_TOKENS", 0)
    jax.clear_caches()
    grouped = np.asarray(csa2(**jax.device_put(host), bq=6), np.float32)
    np.testing.assert_array_equal(actual, grouped)


@pytest.mark.parametrize("batch", [8, 48])
def test_swa_only_matches_reference(benchmark, batch):
    """main_kv=None is attention over the SWA window alone (compress ratio 0)."""
    host = benchmark.make_inputs(batch, 6, 64, varied_counts=False)
    host["main_lengths"] = np.zeros_like(host["main_lengths"])
    inputs = dict(host, main_kv=None, main_kv_scale=None)
    del inputs["main_lengths"]
    if jax.default_backend() != "tpu":
        arrays = jax.tree.map(jnp.asarray, inputs)
        mesh = jax.sharding.AbstractMesh(
            (1,),
            ("core",),
            abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
        )
        with jax.sharding.use_abstract_mesh(mesh):
            traced = jax.make_jaxpr(lambda data: csa2(**data, bq=6))(arrays)
        assert traced.out_avals[0].shape == host["q"].shape
        return
    expected = benchmark.reference(host, range(batch * 6))
    actual = csa2(**jax.device_put(inputs), bq=6)
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)


@pytest.mark.parametrize("page_size", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("banked", [False, True])
def test_row_packed_swa_matches_native(benchmark, page_size, banked):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = _serving_verify_inputs(benchmark, 2, page_size, 8192, page_size * 2)
    expected = benchmark.reference(host, range(12))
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


@pytest.mark.parametrize("banked", [False, True])
def test_published_word_pool_attention(benchmark, banked):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU and SparseCore operations require TPU")
    from vllm_torchtpu.kernels.mla.paged_swa import swa_word_pages, write_swa_word_pool

    page_size = 32
    host = _serving_verify_inputs(benchmark, 2, page_size, 8192, page_size * 2)
    expected = benchmark.reference(host, range(12))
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


@pytest.mark.parametrize("num_tokens", [6, 7])
@pytest.mark.parametrize("heads", [16, 64])
def test_decode_reuses_executable_across_request_boundaries(
    benchmark, num_tokens, heads
):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    batch, page_size = 4, 64
    host = benchmark.make_inputs(batch, num_tokens, heads, page_size=page_size)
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
        expected[: starts[-1]] = benchmark.reference(data, range(starts[-1]))
        actual = np.asarray(executable(jax.device_put(data)), np.float32)
        np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=3e-2)
        np.testing.assert_array_equal(actual[starts[-1] :], 0)


@pytest.mark.parametrize("requests", [0, 1, 2])
def test_decode_bucket_zeroes_padding_rows(benchmark, requests):
    """A served decode bucket: 64 request slots, 16 rows, 6-token requests.

    Rows past the last request get no query tile; they must still be zero.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    tokens, slots, real = 16, 64, 6 * requests
    host = benchmark.make_inputs(max(requests, 1), 6, 64)
    for key in ("q", "main_kv", "main_kv_scale", "positions", "rope_cache"):
        value = host[key][:real]
        host[key] = np.concatenate(
            (value, np.zeros((tokens - real, *value.shape[1:]), value.dtype))
        )
    host["main_lengths"] = np.where(np.arange(tokens) < real, 512, 0).astype(np.int32)
    starts = np.full(slots + 1, real, np.int32)
    starts[: requests + 1] = np.arange(requests + 1) * 6
    metadata = np.zeros((slots, host["swa_metadata"].shape[1]), np.int32)
    metadata[:requests] = host["swa_metadata"][:requests]
    host.update(starts=starts, swa_metadata=metadata)
    actual = np.asarray(csa2(**jax.device_put(host), bq=6), np.float32)
    if real:
        expected = benchmark.reference(host, range(real))
        np.testing.assert_allclose(actual[:real], expected, atol=3e-3, rtol=3e-2)
    np.testing.assert_array_equal(actual[real:], 0)


@pytest.mark.parametrize("half", [0, 1])
@pytest.mark.parametrize("swa_only", [False, True])
def test_stage_copies_columns_and_leaves_attention_unchanged(benchmark, half, swa_only):
    """``stage``: the requested columns come back bit for bit (every row chunk
    lands, NaN byte patterns included) and the attention is the unstaged
    call's, at the served decode bucket (16 rows, 64 request slots)."""
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    tokens, slots, requests = 16, 64, 2
    host = benchmark.make_inputs(requests, 6, 64)
    real = 6 * requests
    for key in ("q", "main_kv", "main_kv_scale", "positions", "rope_cache"):
        value = host[key][:real]
        host[key] = np.concatenate(
            (value, np.zeros((tokens - real, *value.shape[1:]), value.dtype))
        )
    host["main_lengths"] = np.where(np.arange(tokens) < real, 512, 0).astype(np.int32)
    starts = np.full(slots + 1, real, np.int32)
    starts[: requests + 1] = np.arange(requests + 1) * 6
    metadata = np.zeros((slots, host["swa_metadata"].shape[1]), np.int32)
    metadata[:requests] = host["swa_metadata"][:requests]
    host.update(starts=starts, swa_metadata=metadata)
    if swa_only:
        host = dict(host, main_kv=None, main_kv_scale=None)
        del host["main_lengths"]
    rng = np.random.default_rng(7)
    # wo_a's shape: a core's half starts at column half * 4096.
    source = rng.integers(0, 256, size=(4096, 8192), dtype=np.uint8)
    width, offset = 4096, half * 4096
    inputs = jax.device_put(host)
    plain = csa2(**inputs, bq=6)
    output, staged = csa2(
        **inputs,
        bq=6,
        stage=jnp.asarray(source).view(jnp.float8_e4m3fn),
        stage_offset=jnp.asarray([offset], jnp.int32),
        stage_width=width,
    )
    np.testing.assert_array_equal(
        np.asarray(staged).view(np.uint8), source[:, offset : offset + width]
    )
    np.testing.assert_array_equal(
        np.asarray(output).view(np.uint16), np.asarray(plain).view(np.uint16)
    )
    # The attention placed in VMEM (``vmem_output``) is the same attention.
    in_vmem, _ = csa2(
        **inputs,
        bq=6,
        stage=jnp.asarray(source).view(jnp.float8_e4m3fn),
        stage_offset=jnp.asarray([offset], jnp.int32),
        stage_width=width,
        vmem_output=True,
    )
    np.testing.assert_array_equal(
        np.asarray(in_vmem).view(np.uint16), np.asarray(plain).view(np.uint16)
    )


def test_stage_rejects_bad_shapes(benchmark):
    host = benchmark.make_inputs(2, 6, 64)
    inputs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), host)
    stage = jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn)
    offset = jax.ShapeDtypeStruct((1,), jnp.int32)
    for width in (0, 100, 8320):
        with pytest.raises(ValueError, match="stage"):
            jax.eval_shape(
                lambda data, s, o, w=width: csa2(
                    **data, bq=6, stage=s, stage_offset=o, stage_width=w
                ),
                inputs,
                stage,
                offset,
            )
