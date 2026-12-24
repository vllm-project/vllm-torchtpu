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
"""Unit tests for `all_gather_packed`."""

import pytest
import torch

from vllm_torchtpu.distributed.collectives import all_gather_packed


class _EchoGroup:
    """One rank alone: returns what it is given, keeping it for the next group."""

    world_size = 1

    def __init__(self) -> None:
        self.sent: list[torch.Tensor] = []

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.sent.append(tensor)
        return tensor


class _RanksGroup:
    """Rank 0 of a group whose other ranks sent `others` (their flat buffers)."""

    def __init__(self, others: list[torch.Tensor]) -> None:
        self.others = others
        self.world_size = 1 + len(others)
        self.calls: list[tuple[tuple[int, ...], torch.dtype, int]] = []

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.calls.append((tuple(tensor.shape), tensor.dtype, dim))
        return torch.cat([tensor, *self.others], dim=dim)


def _routing(rank: int, rows: int, topk: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(rank)
    weights = torch.randn(rows, topk, generator=gen).to(torch.bfloat16)
    # Bit patterns a value-converting path would not keep.
    weights[0, :4] = torch.tensor([float("nan"), float("-inf"), -0.0, 1e-40])
    ids = torch.randint(-1, 2**31 - 1, (rows, topk), generator=gen, dtype=torch.int32)
    scales = torch.rand(rows, generator=gen, dtype=torch.float32)
    scales[1] = float("nan")
    return [weights, ids, scales]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def test_all_gather_packed_returns_every_rank_bit_for_bit() -> None:
    rows, topk, world_size = 6, 8, 4
    ranks = [_routing(r, rows, topk) for r in range(world_size)]
    others = []
    for tensors in ranks[1:]:
        echo = _EchoGroup()
        all_gather_packed(tensors, echo)
        others.extend(echo.sent)
    group = _RanksGroup(others)

    out = all_gather_packed(ranks[0], group)

    # One collective, one flat int32 buffer per rank.
    assert group.calls == [((rows * (topk + topk + 1),), torch.int32, 0)]
    for i, got in enumerate(out):
        want = torch.cat([tensors[i] for tensors in ranks], dim=0)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert torch.equal(_bits(got), _bits(want))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int8])
def test_all_gather_packed_keeps_each_dtype(dtype: torch.dtype) -> None:
    x = torch.arange(-12, 12).reshape(4, 6).to(dtype)
    (out,) = all_gather_packed([x], _RanksGroup([]))
    assert out.dtype == dtype and torch.equal(out, x)


def test_all_gather_packed_refuses_eight_byte_elements() -> None:
    with pytest.raises(TypeError, match="float64"):
        all_gather_packed([torch.zeros(2, 2, dtype=torch.float64)], _RanksGroup([]))
