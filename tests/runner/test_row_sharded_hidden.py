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
"""row_sharded_hidden.select_rows on TP row blocks against the index_select
of the full rows, every rank, out-of-range indices included; and when the
runner has a target hand its final hidden states over row-sharded."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_torchtpu.layers.core.sequence_layout import AllSequenceLayoutPlanner
from vllm_torchtpu.runner import row_sharded_hidden
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


def _select_on_every_rank(
    full: torch.Tensor, rows: torch.Tensor, tp: int
) -> list[torch.Tensor]:
    """select_rows on each rank's block of ``full``, with the all-gather
    done across the ranks' calls: one pass records what each rank sends,
    a second hands every rank the concatenation."""
    blocks = full.chunk(tp)
    sent: list[torch.Tensor] = []

    def record(x: torch.Tensor, dim: int) -> torch.Tensor:
        sent.append(x)
        return torch.cat([x] * tp, dim)

    def gather(x: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.cat(sent, dim)

    target = "vllm_torchtpu.runner.row_sharded_hidden.tensor_model_parallel_all_gather"
    with patch(target, record):
        for block in blocks:
            row_sharded_hidden.select_rows(block, rows, tp)
    with patch(target, gather):
        return [row_sharded_hidden.select_rows(block, rows, tp) for block in blocks]


@pytest.mark.parametrize("tp", [2, 8])
def test_select_rows_matches_full_index_select(tp: int) -> None:
    torch.manual_seed(0)
    num_tokens, hidden = 64 * tp, 48
    full = torch.randn(num_tokens, hidden).to(torch.bfloat16)
    rows = torch.tensor(
        [num_tokens - 1, 0, 5, 64, 64 * tp - 65, 3 * tp, 7, 7], dtype=torch.int32
    )
    want = torch.index_select(full, 0, rows)
    for got in _select_on_every_rank(full, rows, tp):
        assert torch.equal(got, want)


def test_select_rows_clamps_to_the_full_row_space() -> None:
    tp, num_tokens = 4, 32
    full = torch.arange(num_tokens * 3, dtype=torch.float32).view(num_tokens, 3)
    rows = torch.tensor([-1, num_tokens, num_tokens + 9, 9], dtype=torch.int32)
    want = full[rows.clamp(0, num_tokens - 1)]
    for got in _select_on_every_rank(full, rows, tp):
        assert torch.equal(got, want)


def test_one_row_shard_is_index_select() -> None:
    full = torch.randn(16, 4)
    rows = torch.tensor([3, 0, 15], dtype=torch.int32)
    assert torch.equal(
        row_sharded_hidden.select_rows(full, rows, 1), torch.index_select(full, 0, rows)
    )


def test_row_shards_of() -> None:
    hidden = torch.zeros(128, 4)
    target = (
        "vllm_torchtpu.runner.row_sharded_hidden.get_tensor_model_parallel_world_size"
    )
    with patch(target, return_value=8):
        assert row_sharded_hidden.row_shards_of(hidden, 128) == 1
        assert row_sharded_hidden.row_shards_of(hidden, 1024) == 8
        with pytest.raises(ValueError):
            row_sharded_hidden.row_shards_of(hidden, 512)


class _Target:
    """A target whose steps of >= 1024 tokens return 1/8 of the rows once
    sharded."""

    def __init__(self) -> None:
        self.sharded = False

    def shard_final_hidden_states(self) -> None:
        self.sharded = True

    def final_hidden_state_rows(self, num_tokens: int) -> int:
        return num_tokens // 8 if self.sharded and num_tokens >= 1024 else num_tokens


def _runner(**attrs) -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner.model = _Target()
    runner.is_pooling_model = False
    runner.sequence_layout_planner = AllSequenceLayoutPlanner()
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.drafter = None
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: 4)
    runner._hidden_states_dtype = torch.float32
    runner.device = torch.device("cpu")
    for name, value in attrs.items():
        setattr(runner, name, value)
    return runner


def test_runner_shards_when_only_the_lm_head_reads_the_final_states() -> None:
    runner = _runner()
    assert runner._shard_final_hidden_states()
    assert runner.model.sharded


@pytest.mark.parametrize(
    "attrs",
    [
        {"is_pooling_model": True},
        {"sequence_layout_planner": SimpleNamespace()},
        {"parallel_config": SimpleNamespace(pipeline_parallel_size=2)},
        {"drafter": object.__new__(Eagle3Proposer)},
        {"model": SimpleNamespace()},
    ],
)
def test_runner_keeps_full_rows_for_other_readers(attrs: dict) -> None:
    runner = _runner(**attrs)
    assert not runner._shard_final_hidden_states()
    assert not getattr(runner.model, "sharded", False)


def test_dummy_final_hidden_matches_the_model_rows() -> None:
    runner = _runner(_final_rows_sharded=False)
    hidden, row_shards = runner._dummy_final_hidden(2048)
    assert hidden.shape == (2048, 4) and row_shards == 1
    runner._final_rows_sharded = runner._shard_final_hidden_states()
    hidden, row_shards = runner._dummy_final_hidden(2048)
    assert hidden.shape == (256, 4) and row_shards == 8
    hidden, row_shards = runner._dummy_final_hidden(512)
    assert hidden.shape == (512, 4) and row_shards == 1
