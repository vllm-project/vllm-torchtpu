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
"""Host tests of the second-path step: the second request's rows, metadata
and Engram staging, and the winner's rows replacing the first's."""

import numpy as np
import pytest
import torch

from tests.models.hy_v4_flash.settings_test_utils import install_settings
from vllm_torchtpu.models.hy_v4_flash import tree
from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import EngramStaging

Q, WIDTH, BLOCK = 4, 3, 8


def _second_request(depth):
    input_ids = torch.tensor([5, 6, 7, 8, 0, 0, 0, 0, 0, 0])
    positions = torch.tensor([13, 14, 15, 16, 0, 0, 0, 0, 0, 0])
    mask = torch.tensor([False] * 4 + [True] * 6)
    qsl = torch.tensor([0, 4, 4, 4], dtype=torch.int32)
    seq_lens = torch.tensor([17, 0, 0], dtype=torch.int32)
    tables = torch.tensor([3, 9, 4, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    distribution = torch.tensor([0, 1, 1], dtype=torch.int32)
    path = torch.tensor([[6, 2, 1, 1]])
    plan = torch.tensor([0, 7, 0, 0, 0, 5, 0, 0], dtype=torch.int32)
    got = tree.add_second_request(
        input_ids,
        positions,
        qsl,
        seq_lens,
        tables,
        distribution,
        path,
        torch.tensor([depth], dtype=torch.int32),
        mask,
        plan,
        q=Q,
        width=WIDTH,
        block_size=BLOCK,
    )
    return input_ids, positions, mask, plan, got


def test_adds_the_path_as_a_second_request_on_a_scratch_page():
    input_ids, positions, mask, plan, got = _second_request(2)
    qsl, seq_lens, tables, distribution, main = got

    assert input_ids.tolist() == [5, 6, 7, 8, 5, 6, 2, 1, 0, 0]
    assert positions.tolist()[:8] == [13, 14, 15, 16] * 2
    assert mask.tolist() == [False] * 8 + [True] * 2
    assert qsl.tolist() == [0, 4, 8, 8]
    assert seq_lens.tolist() == [17, 17, 0]
    # Position 13 sits in the request's second page (9).
    assert tables.tolist() == [3, 9, 4, 3, tree.SCRATCH_PAGE, 4, 0, 0, 0]
    assert distribution.tolist() == [0, 2, 2] and main.tolist() == [9]
    # Each group's pending copy back stays first; the copy to the scratch
    # page follows.
    assert plan.tolist() == [0, 7, 9, tree.SCRATCH_PAGE, 0, 5, 9, tree.SCRATCH_PAGE]


def test_a_step_without_a_branch_keeps_one_request_and_copies_nothing():
    _, _, mask, plan, got = _second_request(0)
    qsl, seq_lens, _, distribution, _ = got

    assert mask.tolist() == [False] * 4 + [True] * 6
    assert qsl.tolist() == [0, 4, 4, 4]
    assert seq_lens.tolist() == [17, 0, 0]
    assert distribution.tolist() == [0, 1, 1]
    # The pending copies back stay; the copies to the scratch page are
    # no-ops (source equals destination).
    s = tree.SCRATCH_PAGE
    assert plan.tolist() == [0, 7, s, s, 0, 5, s, s]


def _winner(second_drafts, greedy):
    hidden = torch.arange(10, dtype=torch.float32)[:, None].repeat(1, 2)
    input_ids = torch.tensor([5, 6, 7, 8, *second_drafts, 0, 0])
    snapshot = torch.arange(10, dtype=torch.int32)[:, None, None] * 10
    mask = torch.tensor([False] * 8 + [True] * 2)
    plan = torch.tensor([3, 3, 9, 0, 3, 3, 9, 0], dtype=torch.int32)
    got = tree.keep_the_winner(
        hidden,
        input_ids,
        mask,
        torch.tensor([9], dtype=torch.int32),
        [snapshot],
        torch.tensor(greedy),
        plan,
        q=Q,
        skipped=99,
    )
    return got, input_ids, snapshot, mask, plan


def test_the_second_window_replaces_the_first_where_it_accepts_more():
    # The target's greedy tokens: 6 then 2 then 1 then 0 after the bonus, so
    # the first window accepts 1 draft (6) and the second all 3 (6, 2, 1).
    greedy = [6, 9, 9, 3, 6, 2, 1, 0]
    got, input_ids, snapshot, mask, plan = _winner([5, 6, 2, 1], greedy)

    assert got[:, 0].tolist() == [4, 5, 6, 7, 4, 5, 6, 7, 8, 9]
    assert input_ids.tolist()[:4] == [5, 6, 2, 1]
    assert snapshot[:4, 0, 0].tolist() == [40, 50, 60, 70]
    assert mask.tolist() == [False] * 4 + [True] * 6
    # The copy back of the scratch page to page 9 in both groups, and
    # nothing else.
    scratch = tree.SCRATCH_PAGE
    assert plan.tolist() == [scratch, 9, scratch, scratch] * 2


def test_the_first_window_stays_on_a_tie_or_a_skipped_draft():
    # Both accept 1 draft; then a skipped draft (99) the target would take.
    for second, greedy in (
        ([5, 6, 3, 3], [6, 9, 9, 9, 6, 2, 1, 0]),
        ([5, 99, 7, 8], [99, 7, 8, 0, 99, 7, 8, 0]),
    ):
        got, input_ids, snapshot, _, plan = _winner(second, greedy)
        assert got[:4, 0].tolist() == [0, 1, 2, 3]
        assert input_ids.tolist()[:4] == [5, 6, 7, 8]
        assert snapshot[:4, 0, 0].tolist() == [0, 10, 20, 30]
        assert plan.tolist() == [tree.SCRATCH_PAGE] * 8


def test_stages_the_second_requests_engram_inputs_like_the_firsts():
    layout = EngramStaging(max_tokens=10, max_reqs=3, orders=2)
    staging = np.zeros(layout.size, dtype=np.int32)
    tokens = staging[: layout.lookback].reshape(3, 10)
    # Token t's id at p-1 and p-2: an earlier token of the chunk, or the
    # request's lookback (10 + m).
    tokens[0, :4] = [10, 0, 1, 2]
    tokens[1, :4] = [11, 10, 0, 1]
    tokens[2, :4] = 1
    staging[layout.lookback : layout.lookback + 2] = [41, 40]
    staging[layout.requests] = 0
    staging[layout.requests + 3] = 4
    staging[layout.num_reqs] = 1
    fields = staging[layout.carry :].reshape(-1, 3)
    fields[:, 0] = np.arange(1, fields.shape[0] + 1)

    tree.stage_second_request(staging, layout, num_tokens=10, q=Q)

    assert tokens[0, 4:8].tolist() == [12, 4, 5, 6]
    assert tokens[1, 4:8].tolist() == [13, 12, 4, 5]
    assert tokens[2, :8].tolist() == [1] * 8
    lookbacks = staging[layout.lookback : layout.requests].reshape(3, 2)
    assert lookbacks[1].tolist() == [41, 40]
    requests = staging[layout.requests : layout.num_reqs].reshape(2, 3)
    assert requests[:, 1].tolist() == [4, 4] and staging[layout.num_reqs] == 2
    assert (fields[:, 1] == fields[:, 0]).all()


def test_refuses_dsa_compaction_in_the_second_path_programs(monkeypatch):
    install_settings(monkeypatch, dsa_sc_compact=2, dsa_sc_compact_min_tokens=32)
    tree.check_compaction(16)
    install_settings(monkeypatch, dsa_sc_compact=2, dsa_sc_compact_min_tokens=16)
    with pytest.raises(NotImplementedError, match="above 16"):
        tree.check_compaction(16)
    install_settings(monkeypatch, dsa_sc_compact=0, dsa_sc_compact_min_tokens=16)
    tree.check_compaction(16)
