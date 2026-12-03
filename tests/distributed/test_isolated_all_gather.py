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
"""isolated_all_gather: synchronized when eager, the plain all-gather when compiled."""

from types import SimpleNamespace

import pytest
import torch
import vllm.distributed

from vllm_torchtpu import utils
from vllm_torchtpu.distributed.collectives import isolated_all_gather


def _two_rank_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.cat([x, x], dim=dim)


@pytest.fixture
def events(monkeypatch) -> list[tuple[str, torch.Tensor]]:
    recorded: list[tuple[str, torch.Tensor]] = []

    def gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        recorded.append(("gather", x))
        return _two_rank_gather(x, dim)

    def synchronize(t: torch.Tensor, wait: bool = True) -> None:
        assert wait
        recorded.append(("sync", t))

    group = SimpleNamespace(all_gather=gather)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        vllm.distributed, "tensor_model_parallel_all_gather", _two_rank_gather
    )
    monkeypatch.setattr(utils, "synchronize_tensors", synchronize)
    return recorded


def test_eager_gather_runs_on_a_copy_between_synchronizations(events):
    x = torch.arange(6.0).reshape(3, 2)
    out = isolated_all_gather(x, dim=0)
    assert [name for name, _ in events] == ["sync", "gather", "sync"]
    (_, synced), (_, gathered_input), (_, synced_output) = events
    assert synced is gathered_input and synced is not x
    torch.testing.assert_close(synced, x)
    assert synced_output is out
    torch.testing.assert_close(out, _two_rank_gather(x, 0))


def test_compiled_gather_is_the_plain_all_gather(events):
    compiled = torch.compile(
        lambda x: isolated_all_gather(x, dim=0), backend="eager", fullgraph=True
    )
    x = torch.arange(6.0).reshape(3, 2)
    torch.testing.assert_close(compiled(x), _two_rank_gather(x, 0))
    assert events == []
