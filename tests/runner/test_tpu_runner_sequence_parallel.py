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
"""The runner side of row-gated sequence-parallel MoE.

The communicator and the MoE layers read `sequence_parallel.is_active()` to
decide whether a step's rows are sliced over TP. Nothing but the runner sets
it, so if `forward_model` stopped recording each step's form, every step
would silently take one form and row gating would be inert. These tests pin
that wiring and the per-rank padding mask that goes with a sliced step.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter import sequence_parallel
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

pytestmark = pytest.mark.cpu_test

THRESHOLD = 512


@pytest.fixture
def sp_on(monkeypatch):
    monkeypatch.setattr(sequence_parallel, "enabled", lambda: True)
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *a: THRESHOLD)


@pytest.mark.parametrize("rows,sliced", [(8, False), (511, False), (512, True)])
def test_forward_model_records_the_form_of_each_step(sp_on, monkeypatch, rows, sliced):
    """The model runs with `is_active()` equal to the step's form, whatever
    the previous step left behind."""
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", not sliced)
    seen = []

    def model(**kwargs):
        seen.append(sequence_parallel.is_active())
        return torch.zeros(rows, 4)

    runner = SimpleNamespace(model=model)
    positions = torch.arange(rows)
    out, aux = TPUModelRunner.forward_model(runner, positions, positions)
    assert seen == [sliced]
    assert out.shape == (rows, 4) and aux is None


def test_forward_model_leaves_sequence_parallel_off_when_disabled(monkeypatch):
    monkeypatch.setattr(sequence_parallel, "enabled", lambda: False)
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", True)
    runner = SimpleNamespace(model=lambda **kwargs: torch.zeros(4096, 4))
    positions = torch.arange(4096)
    TPUModelRunner.forward_model(runner, positions, positions)
    assert sequence_parallel.is_active() is False


def _padding_runner(tp, max_tokens=1024):
    return SimpleNamespace(
        _token_padding_state=TokenPaddingState.create(
            max_tokens, device="cpu", track_valid_tokens=True
        ),
        _last_sequence_layout_plan=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )


def _mask(runner, rows):
    return runner._token_padding_state.get_local_padding_mask(rows).tolist()


def _rank_view_after_update(tp_rank, **kwargs):
    """TP rank `tp_rank` of TP4 after a 512-row step with 300 real rows: the
    runner's whole mask and count, and the 128 rows its sequence-parallel MoE
    layer reads (`_local_padding_mask`)."""
    from vllm_torchtpu.layers.adapter.token_padding import _local_padding_mask

    runner = _padding_runner(tp=4)
    state = TokenPaddingState.create(
        1024,
        device="cpu",
        track_valid_tokens=True,
        sequence_parallel_rank=tp_rank,
        sequence_parallel_size=4,
    )
    runner._token_padding_state = state
    TPUModelRunner._token_padding_update(runner, 512, num_valid_tokens=300, **kwargs)
    local = _local_padding_mask(state, 128, is_sequence_parallel=True)
    return _mask(runner, 512), state.get_local_valid_tokens().item(), local.tolist()


@pytest.mark.parametrize("tp_rank,rank_valid", [(0, 128), (1, 128), (2, 44), (3, 0)])
def test_a_sliced_step_masks_this_ranks_slice(tp_rank, rank_valid):
    """A sliced step's request writes the whole step's mask and count, from
    which each TP rank's layer reads its own 128 rows: ranks 0 and 1 see no
    padding, rank 2 its last 84 rows (384 - 300) and rank 3 all 128."""
    whole, count, local = _rank_view_after_update(tp_rank, rows_sliced=True)
    assert whole == [i >= 300 for i in range(512)]
    assert count == 300
    assert local == [i >= rank_valid for i in range(128)]


@pytest.mark.parametrize("tp_rank,rank_valid", [(0, 128), (1, 128), (2, 44), (3, 0)])
def test_each_tp_rank_reads_its_rows_of_the_whole_step_mask(tp_rank, rank_valid):
    """The same step without the sliced request: the same mask, count and
    rank views."""
    whole, count, local = _rank_view_after_update(tp_rank)
    assert whole == [i >= 300 for i in range(512)]
    assert count == 300
    assert local == [i >= rank_valid for i in range(128)]


@pytest.mark.parametrize("rows,valid,tp_rank", [(512, 300, 2), (16, 5, 3)])
def test_the_full_mask_is_written_unless_the_rows_are_sliced(
    monkeypatch, rows, valid, tp_rank
):
    """By default a step gets the full mask on every rank: a path that reads
    every row must not see other ranks' real rows as padding."""
    monkeypatch.setattr(tpu_runner, "get_tensor_model_parallel_rank", lambda: tp_rank)
    runner = _padding_runner(tp=4)
    TPUModelRunner._token_padding_update(runner, rows, num_valid_tokens=valid)
    assert _mask(runner, rows) == [i >= valid for i in range(rows)]
    assert runner._token_padding_state.get_local_valid_tokens().item() == valid
