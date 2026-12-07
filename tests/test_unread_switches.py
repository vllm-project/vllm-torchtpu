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
from pathlib import Path

import pytest

import vllm_torchtpu
from vllm_torchtpu import unread_switches
from vllm_torchtpu.unread_switches import (
    DROPPED,
    log_unread_switches,
    names_read_by_package,
)

PACKAGE = Path(vllm_torchtpu.__file__).resolve().parent


@pytest.fixture(scope="module")
def read_by_package() -> set[str]:
    return names_read_by_package(PACKAGE, skip=[Path(unread_switches.__file__)])


def test_names_are_quoted_names_outside_the_skipped_files(tmp_path):
    (tmp_path / "a.py").write_text("envs = {\"TPU_ONE\": 1}\nos.getenv('XCLIMB_TWO')\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text(
        '# TPU_COMMENT is no read\nx = "VLLM_TPU_THREE"\n'
    )
    (tmp_path / "skip.py").write_text('DROPPED = {"TPU_GONE": "why"}\n')
    names = names_read_by_package(tmp_path, skip=[tmp_path / "skip.py"])
    assert names == {"TPU_ONE", "XCLIMB_TWO", "VLLM_TPU_THREE"}


def test_this_tree_reads_its_registered_switches(read_by_package):
    assert {
        "TPU_DEFER_STEP",
        "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX",
        "TPU_PREFIX_AWARE_MAX_LONG_RUNNING",
        "TPU_PREFIX_AWARE_LONG_TOKENS",
        "TPU_STAGE_TIMING_SAMPLE_INTERVAL",
    } <= read_by_package


def test_every_listed_drop_is_read_nowhere_in_this_tree(read_by_package):
    assert not set(DROPPED) & read_by_package


def test_set_switches_nobody_reads_are_listed_drops_first():
    environ = {
        "TPU_PREFIX_AWARE_STEP_FILL": "1",
        "TPU_MADE_UP": "3",
        "VLLM_TPU_FOLLOW_SHARED_PREFIX": "1",
        "TPU_DEFER_STEP": "1",
        "TPU_WORKER_ID": "0",
        "HOME": "/root",
    }
    found = unread_switches.unread_switches(environ, read={"TPU_DEFER_STEP"})
    assert [(name, value) for name, value, _ in found] == [
        ("TPU_PREFIX_AWARE_STEP_FILL", "1"),
        ("VLLM_TPU_FOLLOW_SHARED_PREFIX", "1"),
        ("TPU_MADE_UP", "3"),
    ]
    assert "Ruling 462" in found[0][2]
    assert found[2][2] is None


def test_the_engine_start_print(monkeypatch):
    lines = []
    monkeypatch.setattr(
        unread_switches.logger, "info", lambda msg, *a: lines.append(msg % a)
    )
    monkeypatch.setattr(
        unread_switches.logger, "warning", lambda msg, *a: lines.append(msg % a)
    )
    log_unread_switches({"TPU_DEFER_STEP": "1"})
    log_unread_switches(
        {"TPU_PREFIX_AWARE_TIER_WARMTH": "1", "TPU_PREFIX_AWARE_STEP_FILL": "1"}
    )
    assert lines[0] == "Switches set but not read by this tree: none."
    assert lines[1].startswith(
        "Switches set but not read by this tree: TPU_PREFIX_AWARE_STEP_FILL=1 "
        "(same-step tail fill"
    )
    assert "TPU_PREFIX_AWARE_TIER_WARMTH=1 (offload-tier warmth" in lines[1]
