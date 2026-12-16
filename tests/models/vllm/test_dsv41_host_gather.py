# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-exact coverage for paired host table gathering."""

import pytest
import torch

from vllm_torchtpu.models.vllm.deepseek_v41.common.host_gather import (
    PairedRowGather,
    gather_weight_scale,
)


@pytest.mark.cpu_test
@pytest.mark.parametrize("rows", [0, 1, 17, 1152])
@pytest.mark.parametrize("dim,blocks", [(32, 1), (256, 8), (96, 3)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layer_slice", [False, True])
def test_gather_weight_scale(
    rows: int, dim: int, blocks: int, index_dtype: torch.dtype, layer_slice: bool
) -> None:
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
@pytest.mark.parametrize("tokens", [16, 160])
def test_paired_row_gather_refills_its_outputs(tokens: int) -> None:
    # One gather per staging buffer serves every later step's indices; 160
    # tokens x 8 heads takes the two-thread split.
    generator = torch.Generator().manual_seed(7)
    weight = torch.randint(256, (97, 256), dtype=torch.uint8, generator=generator)
    scales = torch.randint(256, (97, 8), dtype=torch.uint8, generator=generator)
    raw_out = torch.empty((tokens * 8, 256), dtype=torch.uint8)
    scale_out = torch.empty((tokens * 8, 8), dtype=torch.uint8)
    gather = PairedRowGather(weight, scales, raw_out, scale_out)
    for _ in range(3):
        hashes = torch.randint(
            97, (tokens, 3, 8), dtype=torch.int32, generator=generator
        )
        indices = hashes[:, 1]
        gather(indices)
        assert torch.equal(raw_out, weight[indices.flatten().long()])
        assert torch.equal(scale_out, scales[indices.flatten().long()])
    with pytest.raises(ValueError, match="shapes do not match"):
        gather(hashes[:1, 1])
