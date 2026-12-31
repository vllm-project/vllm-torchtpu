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
"""`TpSmallAllGather` returns vLLM's all-gather layout, bit for bit.

The kernel's semantics (slot k of every rank's ``[n, m, 128]`` output holds
rank k's block) are stood in for on CPU: one pass records every rank's
flattened block, a second returns them stacked.
"""

import pytest
import torch

from vllm_torchtpu.distributed import tp_small_all_gather
from vllm_torchtpu.kernels.collectives import small_all_gather

N = 8


def _gather(op) -> tp_small_all_gather.TpSmallAllGather:
    gather = object.__new__(tp_small_all_gather.TpSmallAllGather)
    gather._n = N
    gather._op = op
    return gather


def _rank_inputs(rows: int, width: int, dtype: torch.dtype) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(rows * 1000 + width)
    xs = [
        torch.randint(-(2**31), 2**31 - 1, (rows, width), generator=gen)
        .to(torch.int32)
        .view(dtype)
        for _ in range(N)
    ]
    return xs


@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
@pytest.mark.parametrize("rows,width", [(1, 2), (8, 19), (8, 16), (32, 19), (256, 19)])
def test_matches_vllm_all_gather_layout(rows, width, dtype):
    xs = _rank_inputs(rows, width, dtype)
    assert tp_small_all_gather.TpSmallAllGather.supported(rows, width, dtype)
    blocks = []

    def record(flat):
        blocks.append(flat.clone())
        return torch.zeros((N, *flat.shape), dtype=flat.dtype)

    for x in xs:
        _gather(record)(x)
    slots = torch.stack(blocks)
    for x in xs:
        got = _gather(lambda flat: slots)(x)
        want = torch.cat(xs, dim=-1).reshape(rows, N, width)
        assert torch.equal(got.contiguous().view(torch.int32), want.view(torch.int32))


def test_supported_follows_the_kernel_block_limit():
    lanes = 128
    per_rank = small_all_gather.MAX_BLOCK_BYTES // 4
    assert tp_small_all_gather.TpSmallAllGather.supported(
        per_rank // lanes, lanes, torch.int32
    )
    assert not tp_small_all_gather.TpSmallAllGather.supported(
        per_rank // lanes + 1, lanes, torch.int32
    )


def test_unsupported_payload_takes_vllm_all_gather(monkeypatch):
    rows, width = 256, 258  # TOPK_TOPP's candidates: over the kernel's block limit
    xs = _rank_inputs(rows, width, torch.int32)
    monkeypatch.setattr(
        tp_small_all_gather,
        "tensor_model_parallel_all_gather",
        lambda x, dim: torch.cat(xs, dim=dim),
    )

    def no_kernel(flat):
        raise AssertionError("the kernel took a payload over its block limit")

    got = _gather(no_kernel)(xs[0])
    assert torch.equal(got, torch.cat(xs, dim=-1).reshape(rows, N, width))
