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
"""Unit tests for decode_switches (opt-in fast paths, zero xla_schedule)."""

import pytest

from vllm_torchtpu import decode_switches


def test_all_switches_default_off():
    sw = decode_switches.resolve({})
    assert sw.paths == frozenset()
    for name in decode_switches.PATH_NAMES:
        assert sw.path(name) is False


def test_parent_switches_and_individual_off_list():
    sw = decode_switches.resolve(
        {"TPU_DECODE_FAST_PATHS": "1", "TPU_BATCHED_RPA_VERIFY_BLOCK": "window"}
    )
    assert sw.path("draft_one_query") is True
    assert sw.path("skip_empty_modes") is True
    assert sw.path("skip_interior_masks") is True
    assert sw.path("defer_v_load") is True

    sw_off = decode_switches.resolve(
        {
            "TPU_DECODE_FAST_PATHS": "1",
            "TPU_BATCHED_RPA_VERIFY_BLOCK": "window",
            "TPU_DECODE_FAST_PATHS_OFF": "defer_v_load,draft_one_query",
        }
    )
    assert sw_off.path("skip_empty_modes") is True
    assert sw_off.path("skip_interior_masks") is True
    assert sw_off.path("defer_v_load") is False
    assert sw_off.path("draft_one_query") is False


def test_rejects_unknown_off_name_and_bad_bool():
    with pytest.raises(ValueError, match="unknown path"):
        decode_switches.resolve({"TPU_DECODE_FAST_PATHS_OFF": "bogus"})
    with pytest.raises(ValueError, match="Invalid boolean"):
        decode_switches.resolve({"TPU_DECODE_FAST_PATHS": "maybe"})
