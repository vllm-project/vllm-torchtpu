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
"""`isolated_collective`, `isolated_all_gather`, and `isolated_all_reduce` on CPU."""

import pytest
import torch
import vllm.distributed as vllm_distributed

import vllm_torchtpu.utils as tpu_utils
from vllm_torchtpu.distributed.collectives import (
    isolated_all_gather,
    isolated_all_reduce,
    isolated_collective,
)


@pytest.fixture
def sync_calls(monkeypatch):
    """Records each `synchronize_tensors` call's tensors; every call blocks."""
    calls: list[torch.Tensor] = []

    def record(tensors=None, wait=True):
        assert wait is True
        calls.append(tensors)

    monkeypatch.setattr(tpu_utils, "synchronize_tensors", record)
    return calls


@pytest.mark.parametrize(
    "make_input",
    [
        pytest.param(lambda: torch.arange(6.0).reshape(3, 2), id="contiguous"),
        pytest.param(lambda: torch.arange(12.0).reshape(6, 2)[::2], id="view"),
    ],
)
def test_all_gather_materializes_a_fresh_input_and_the_output(
    monkeypatch, sync_calls, make_input
):
    gathered = torch.arange(8.0).reshape(4, 2)
    seen: list[torch.Tensor] = []

    def fake_all_gather(x, dim=-1):
        assert dim == 0
        # The input was materialized before the collective.
        assert sync_calls == [x]
        seen.append(x)
        return gathered

    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_gather", fake_all_gather
    )
    input_ = make_input()

    assert isolated_all_gather(input_, dim=0) is gathered

    # The gather reads a fresh contiguous copy, even of a contiguous input.
    assert seen[0] is not input_
    assert seen[0].is_contiguous()
    torch.testing.assert_close(seen[0], input_)
    assert sync_calls == [seen[0], gathered]


def test_all_gather_defaults_to_the_last_dim(monkeypatch, sync_calls):
    dims: list[int | None] = []

    def fake_all_gather(x, dim=None):
        dims.append(dim)
        return x

    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_gather", fake_all_gather
    )

    isolated_all_gather(torch.arange(4.0).reshape(2, 2))

    assert dims == [-1]


def test_all_reduce_materializes_a_fresh_input_and_the_output(monkeypatch, sync_calls):
    reduced = torch.tensor([3, 4])
    seen: list[torch.Tensor] = []

    def fake_all_reduce(x):
        assert sync_calls == [x]
        seen.append(x)
        return reduced

    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_reduce", fake_all_reduce
    )
    local = torch.tensor([3, 0])

    assert isolated_all_reduce(local) is reduced

    assert seen[0] is not local
    torch.testing.assert_close(seen[0], local)
    assert sync_calls == [seen[0], reduced]


def test_isolated_collective_skips_copy_when_disabled(sync_calls):
    output = torch.arange(4.0)
    seen: list[torch.Tensor] = []

    def fake_collective(x):
        assert sync_calls == [x]
        seen.append(x)
        return output

    input_ = torch.arange(2.0)

    assert isolated_collective(input_, fake_collective, copy_input=False) is output
    assert seen == [input_]
    assert sync_calls == [input_, output]


def test_isolated_helpers_skip_sync_while_compiling(monkeypatch, sync_calls):
    calls: list[tuple] = []
    gathered, reduced = torch.zeros(4, 2), torch.zeros(2, 2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        vllm_distributed,
        "tensor_model_parallel_all_gather",
        lambda x, dim=-1: calls.append(("gather", x, dim)) or gathered,
    )
    monkeypatch.setattr(
        vllm_distributed,
        "tensor_model_parallel_all_reduce",
        lambda x: calls.append(("reduce", x)) or reduced,
    )
    x = torch.ones(2, 2)

    assert isolated_all_gather(x, dim=0) is gathered
    assert isolated_all_reduce(x) is reduced
    assert calls == [("gather", x, 0), ("reduce", x)]
    assert sync_calls == []


def test_isolated_helpers_compile_fullgraph(monkeypatch, sync_calls):
    monkeypatch.setattr(
        vllm_distributed,
        "tensor_model_parallel_all_gather",
        lambda x, dim=-1: torch.cat([x, x], dim=dim),
    )
    monkeypatch.setattr(
        vllm_distributed,
        "tensor_model_parallel_all_reduce",
        lambda x: x * 2,
    )

    @torch.compile(backend="eager", fullgraph=True)
    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return isolated_all_gather(x, dim=0), isolated_all_reduce(x)

    x = torch.arange(4.0).reshape(2, 2)
    gathered, reduced = fn(x)

    torch.testing.assert_close(gathered, torch.cat([x, x], dim=0))
    torch.testing.assert_close(reduced, x * 2)
    assert sync_calls == []
