# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-exact coverage for paired host table gathering."""

import pytest
import torch

from vllm_torchtpu.models.vllm.deepseek_v41.common.host_gather import (
    gather_weight_scale,
)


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
@pytest.mark.parametrize("bad_row", [0, 1023, 2047])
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
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("tokens", [2, 16, 127, 128, 300])
def test_round_trip_trim_copies_small_steps_on_the_caller(
    monkeypatch, trim: bool, tokens: int
) -> None:
    from vllm_torchtpu.models.vllm.deepseek_v41.common import host_gather

    monkeypatch.setenv("VLLM_TPU_ENGRAM_ROUND_TRIP_TRIM", str(int(trim)))
    monkeypatch.setenv("VLLM_TPU_ENGRAM_GATHER_THREADS", "2")
    pool = host_gather._gather_pool(1)
    submits = []

    def submit(*args):
        submits.append(args[3].shape[0])
        return pool.submit(*args)

    monkeypatch.setattr(
        host_gather,
        "_gather_pool",
        lambda workers: type("Pool", (), {"submit": submit}),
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
