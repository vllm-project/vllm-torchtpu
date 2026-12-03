# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-exact coverage for paired host table gathering."""

import threading
from concurrent.futures import Future

import pytest
import torch

from vllm_torchtpu.models.vllm.deepseek_v41.common import host_gather
from vllm_torchtpu.models.vllm.deepseek_v41.common.host_gather import (
    gather_weight_scale,
)


@pytest.fixture(autouse=True)
def fresh_pool():
    """Each test's VLLM_TPU_ENGRAM_GATHER_THREADS sizes its own copy pool."""
    host_gather._gather_pool.cache_clear()
    yield
    if host_gather._gather_pool.cache_info().currsize:
        host_gather._gather_pool().shutdown()
    host_gather._gather_pool.cache_clear()


@pytest.mark.cpu_test
@pytest.mark.parametrize("rows", [0, 1, 17, 1152])
@pytest.mark.parametrize("dim,blocks", [(32, 1), (256, 8), (96, 3)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layer_slice", [False, True])
@pytest.mark.parametrize("threads", [1, 2, 3, 4, 7])
def test_gather_weight_scale(
    rows: int,
    dim: int,
    blocks: int,
    index_dtype: torch.dtype,
    layer_slice: bool,
    threads: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", str(threads))
    generator = torch.Generator().manual_seed(123)
    weight = torch.randint(256, (67, dim), dtype=torch.uint8, generator=generator)
    scales = torch.randint(256, (67, blocks), dtype=torch.uint8, generator=generator)
    indices = torch.randint(
        67,
        (rows, 2, 3) if layer_slice else (rows,),
        dtype=index_dtype,
        generator=generator,
    )
    if layer_slice:
        indices = indices[:, 1, :]
    if rows:
        indices[0] = 66
    count = indices.numel()
    packed = torch.full((count * (dim + blocks) + 9,), 43, dtype=torch.uint8)
    raw_out = packed[: count * dim].view(count, dim)
    scale_out = packed[count * dim : count * (dim + blocks)].view(count, blocks)

    gather_weight_scale(weight, scales, indices, raw_out, scale_out)

    assert torch.equal(raw_out, torch.index_select(weight, 0, indices.flatten()))
    assert torch.equal(scale_out, torch.index_select(scales, 0, indices.flatten()))
    assert torch.all(packed[-9:] == 43)


@pytest.mark.cpu_test
@pytest.mark.parametrize("index", [-(2**31), -1, 67, 2**31 - 1])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_gather_weight_scale_rejects_invalid_row(
    index: int, index_dtype: torch.dtype
) -> None:
    weight = torch.zeros((67, 32), dtype=torch.uint8)
    scales = torch.zeros((67, 1), dtype=torch.uint8)
    with pytest.raises(IndexError, match="outside the host table"):
        gather_weight_scale(
            weight,
            scales,
            torch.tensor([index], dtype=index_dtype),
            torch.empty((1, 32), dtype=torch.uint8),
            torch.empty((1, 1), dtype=torch.uint8),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("bad_row", [0, 1023, 1024, 2047])
def test_gather_weight_scale_rejects_invalid_row_in_any_range(
    bad_row: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", "4")
    indices = torch.zeros((2048, 4), dtype=torch.int64)
    indices[bad_row, 2] = 67
    with pytest.raises(IndexError, match="outside the host table"):
        gather_weight_scale(
            torch.zeros((67, 32), dtype=torch.uint8),
            torch.zeros((67, 1), dtype=torch.uint8),
            indices,
            torch.empty((indices.numel(), 32), dtype=torch.uint8),
            torch.empty((indices.numel(), 1), dtype=torch.uint8),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "threads,tokens,ranges",
    [
        (1, 10, [(0, 10)]),
        # The default halves the tokens.
        (2, 10, [(0, 5), (5, 10)]),
        (4, 10, [(0, 2), (2, 5), (5, 7), (7, 10)]),
        # Fewer tokens than threads: one token per range.
        (4, 3, [(0, 1), (1, 2), (2, 3)]),
    ],
)
def test_gather_weight_scale_splits_tokens_over_threads(
    threads: int,
    tokens: int,
    ranges: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each token range is one row copy: the caller copies the last range and
    pool threads copy the others."""
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", str(threads))
    copy = host_gather._gather_weight_scale
    copies = []

    def spy(weight, scales, indices, raw_out, scale_out):
        # Token t gathers row t, so a range's rows name its tokens.
        span = (int(indices[0, 0]), int(indices[-1, 0]) + 1)
        copies.append((span, threading.current_thread().name))
        copy(weight, scales, indices, raw_out, scale_out)

    monkeypatch.setattr(host_gather, "_gather_weight_scale", spy)
    weight = torch.randint(256, (16, 32), dtype=torch.uint8)
    scales = torch.randint(256, (16, 1), dtype=torch.uint8)
    indices = torch.arange(tokens, dtype=torch.int64)
    raw_out = torch.empty((tokens, 32), dtype=torch.uint8)
    scale_out = torch.empty((tokens, 1), dtype=torch.uint8)

    gather_weight_scale(weight, scales, indices, raw_out, scale_out)

    assert sorted(span for span, _ in copies) == ranges
    caller = threading.current_thread().name
    assert [span for span, name in copies if name == caller] == ranges[-1:]
    assert all(
        name.startswith("engram-gather") for span, name in copies if span != ranges[-1]
    )
    assert torch.equal(raw_out, weight[:tokens])
    assert torch.equal(scale_out, scales[:tokens])


@pytest.mark.cpu_test
def test_gather_weight_scale_waits_for_ranges_when_a_submit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed submit still waits for the ranges already submitted: no pool
    thread may write into the borrowed output after the call returns."""
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", "3")
    first = Future()

    class Pool:
        submits = 0

        def submit(self, *args):
            self.submits += 1
            if self.submits > 1:
                raise RuntimeError("cannot schedule new futures after shutdown")
            # A pool thread still copying when the next submit fails.
            threading.Timer(0.2, first.set_result, (None,)).start()
            return first

    pool = Pool()
    monkeypatch.setattr(host_gather, "_gather_pool", lambda: pool)
    with pytest.raises(RuntimeError, match="cannot schedule"):
        gather_weight_scale(
            torch.zeros((67, 32), dtype=torch.uint8),
            torch.zeros((67, 1), dtype=torch.uint8),
            torch.zeros(10, dtype=torch.int64),
            torch.empty((10, 32), dtype=torch.uint8),
            torch.empty((10, 1), dtype=torch.uint8),
        )
    assert first.done()


@pytest.mark.cpu_test
@pytest.mark.parametrize("threads", ["0", "-4"])
def test_gather_weight_scale_rejects_nonpositive_threads(
    threads: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", threads)
    with pytest.raises(ValueError, match="VLLM_TPU_ENGRAM_GATHER_THREADS: must be > 0"):
        gather_weight_scale(
            torch.zeros((67, 32), dtype=torch.uint8),
            torch.zeros((67, 1), dtype=torch.uint8),
            torch.zeros(2, dtype=torch.int64),
            torch.empty((2, 32), dtype=torch.uint8),
            torch.empty((2, 1), dtype=torch.uint8),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("tokens", [2, 16, 127, 128, 300])
def test_round_trip_trim_copies_small_steps_on_the_caller(
    monkeypatch, trim: bool, tokens: int
) -> None:
    monkeypatch.setenv("VLLM_TPU_ENGRAM_ROUND_TRIP_TRIM", str(int(trim)))
    pool = host_gather._gather_pool()
    submits = []

    def submit(*args):
        submits.append(args[3].shape[0])
        return pool.submit(*args)

    monkeypatch.setattr(
        host_gather,
        "_gather_pool",
        lambda: type("Pool", (), {"submit": submit}),
    )
    generator = torch.Generator().manual_seed(tokens)
    weight = torch.randint(256, (4096, 64), dtype=torch.uint8, generator=generator)
    scales = torch.randint(256, (4096, 4), dtype=torch.uint8, generator=generator)
    indices = torch.randint(4096, (tokens, 3), dtype=torch.int32, generator=generator)
    raw_out = torch.full((tokens * 3, 64), 7, dtype=torch.uint8)
    scale_out = torch.full((tokens * 3, 4), 7, dtype=torch.uint8)

    gather_weight_scale(weight, scales, indices, raw_out, scale_out)

    flat = indices.flatten().long()
    assert torch.equal(raw_out, weight[flat])
    assert torch.equal(scale_out, scales[flat])
    assert submits == ([] if trim and tokens < 128 else [tokens // 2])


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens,expected_submits",
    [
        (16, []),
        (127, []),
        (128, [32, 32, 32]),
        (300, [75, 75, 75]),
    ],
)
def test_round_trip_trim_with_gather_threads(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    expected_submits: list[int],
) -> None:
    monkeypatch.setenv("VLLM_TPU_ENGRAM_ROUND_TRIP_TRIM", "1")
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", "4")
    pool = host_gather._gather_pool()
    submits: list[int] = []

    def submit(*args):
        submits.append(args[3].shape[0])
        return pool.submit(*args)

    monkeypatch.setattr(
        host_gather,
        "_gather_pool",
        lambda: type("Pool", (), {"submit": submit}),
    )
    generator = torch.Generator().manual_seed(tokens + 1000)
    weight = torch.randint(256, (4096, 64), dtype=torch.uint8, generator=generator)
    scales = torch.randint(256, (4096, 4), dtype=torch.uint8, generator=generator)
    indices = torch.randint(4096, (tokens, 3), dtype=torch.int32, generator=generator)
    raw_out = torch.full((tokens * 3, 64), 7, dtype=torch.uint8)
    scale_out = torch.full((tokens * 3, 4), 7, dtype=torch.uint8)

    gather_weight_scale(weight, scales, indices, raw_out, scale_out)

    flat = indices.flatten().long()
    assert torch.equal(raw_out, weight[flat])
    assert torch.equal(scale_out, scales[flat])
    assert submits == expected_submits
