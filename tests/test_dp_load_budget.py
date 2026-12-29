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
"""Step token budget chosen from the server-wide request load."""

import pytest

from vllm_torchtpu.core import dp_load_budget
from vllm_torchtpu.core.dp_load_budget import Level, LoadBudget, select_level

LEVELS = (Level(8.0, 256), Level(48.0, 512))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.mark.parametrize(
    ("level", "load", "expected"),
    [
        (-1, 7.9, -1),
        (-1, 8.0, 0),
        (-1, 60.0, 1),
        # Hysteresis: a level holds down to 0.75 x its threshold.
        (0, 6.0, 0),
        (0, 5.9, -1),
        (1, 36.0, 1),
        (1, 35.9, 0),
        (1, 2.0, -1),
    ],
)
def test_select_level(level, load, expected):
    assert select_level(LEVELS, level, load) == expected


@pytest.mark.parametrize(
    ("loads", "tokens"),
    [
        # Busy c64-class load takes the 256 chunk; 128-class load drops to 128.
        ((28.0,), 256),
        ((30.0, 18.5), 256),
        ((40.0,), 128),
        # A growing queue returns to 256, then past 192 takes 512.
        ((40.0, 150.0), 256),
        ((150.0, 100.0), 256),
        ((40.0, 150.0, 200.0), 512),
        ((200.0, 150.0), 512),
        ((200.0, 140.0), 256),
        ((200.0, 90.0), 128),
        ((150.0, 90.0), 128),
        ((40.0, 25.0), 128),
        ((40.0, 23.0), 256),
    ],
)
def test_shipped_levels(loads, tokens):
    levels = dp_load_budget.LEVELS
    level = -1
    for load in loads:
        level = select_level(levels, level, load)
    assert levels[level].tokens == tokens
    assert all(a.load < b.load for a, b in zip(levels, levels[1:]))
    assert max(lv.tokens for lv in levels) < dp_load_budget.BASE_TOKENS


@pytest.mark.parametrize("loads", [(8.0,), (23.9,), (30.0, 17.9)])
def test_shipped_levels_keep_the_base_budget_below_24(loads):
    level = -1
    for load in loads:
        level = select_level(dp_load_budget.LEVELS, level, load)
    assert level == -1


def test_budget_follows_the_smoothed_load():
    clock = Clock()
    budget = LoadBudget(0, 1, None, clock, LEVELS, tau_s=20.0)
    budget.publish(1, 0)
    assert budget.budget() is None
    budget.publish(9, 3)
    # The new load only counts from now on.
    assert budget.budget() is None
    clock.t += 5.0
    assert budget.budget() is None
    clock.t += 60.0
    assert budget.budget() == 256
    budget.publish(70, 0)
    budget.budget()
    clock.t += 100.0
    assert budget.budget() == 512
    budget.publish(0, 0)
    budget.budget()
    clock.t += 200.0
    assert budget.budget() is None


def test_ranks_of_a_host_share_load_and_level(tmp_path):
    clock = Clock()
    path = str(tmp_path / "board")
    rank0 = LoadBudget(0, 2, path, clock, LEVELS, 20.0)
    rank1 = LoadBudget(1, 2, path, clock, LEVELS, 20.0)
    rank0.publish(3, 0)
    rank1.publish(4, 2)
    rank0.budget()
    clock.t += 200.0
    # Neither rank alone reaches 8 requests; together they hold 9.
    assert rank1.budget() == 256
    assert rank0.budget() == 256
    assert rank0.smoothed_load == pytest.approx(9.0)


def test_rank_0_unlinks_the_block_once_every_rank_attached(tmp_path):
    clock = Clock()
    path = tmp_path / "board"
    rank0 = LoadBudget(0, 2, str(path), clock, LEVELS, 20.0)
    rank0.budget()
    assert path.exists()
    rank1 = LoadBudget(1, 2, str(path), clock, LEVELS, 20.0)
    rank0.budget()
    assert not path.exists()
    rank1.publish(9, 0)
    rank1.budget()
    clock.t += 200.0
    assert rank0.budget() == 256


def test_a_stale_block_is_reset(tmp_path):
    clock = Clock()
    path = str(tmp_path / "board")
    old = LoadBudget(1, 2, path, clock, LEVELS, 20.0)
    old.publish(60, 0)
    old.budget()
    clock.t += 1000.0
    old.budget()
    clock.t += 3600.0
    new = LoadBudget(1, 2, path, clock, LEVELS, 20.0)
    assert new.budget() is None


def test_block_path_names_the_dp_master():
    class PC:
        data_parallel_master_ip = "10.0.0.1"
        data_parallel_master_port = 29501

    assert dp_load_budget.block_path(PC()).endswith("_10.0.0.1_29501")


def test_prefill_marks_are_shared_and_go_stale(tmp_path):
    now = [100.0]
    path = str(tmp_path / "board")
    a = LoadBudget(0, 3, path, clock=lambda: now[0])
    b = LoadBudget(1, 3, path, clock=lambda: now[0])
    LoadBudget(2, 3, path, clock=lambda: now[0])
    assert not a.others_prefilling() and not b.others_prefilling()
    a.publish_prefill(True)
    # A rank's own mark does not count for it.
    assert b.others_prefilling() and not a.others_prefilling()
    now[0] += dp_load_budget.PREFILL_MARK_S
    assert b.others_prefilling()
    now[0] += 0.01
    assert not b.others_prefilling()
    a.publish_prefill(True)
    a.publish_prefill(False)
    assert not b.others_prefilling()
    # A step with a prompt chunk and nothing more to come counts only while
    # the other ranks schedule that same step.
    a.publish_prefill(False, chunk=True)
    assert b.others_prefilling() and not a.others_prefilling()
    now[0] += dp_load_budget.ROUND_S
    assert b.others_prefilling()
    now[0] += 0.001
    assert not b.others_prefilling()
    # A chunk with more to come is a chunk of this step too, and a step
    # without a chunk clears both marks.
    a.publish_prefill(True)
    assert b._rows[0, dp_load_budget._CHUNK_AT] == now[0]
    now[0] += 0.001
    a.publish_prefill(False)
    assert not b.others_prefilling()
    # The marks leave the load and its level alone.
    a.publish(3, 1)
    b.publish_prefill(True)
    assert a.budget() is None and a.smoothed_load == 4.0
