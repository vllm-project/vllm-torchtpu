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
"""VLLM_TPU_PAW_LOCAL_REFRESH_STEPS and VLLM_TPU_ENGINE_GC_FREEZE_S."""

import time
from unittest.mock import patch

from tests.test_prefix_aware_scheduler import _make_request, _make_scheduler


def _calls(s):
    return s.kv_cache_manager.coordinator.find_longest_cache_hit.call_count


def test_local_warmth_reused_for_refresh_steps():
    now = time.time()
    reqs = [_make_request("a", arrival_time=now - 2), _make_request("b", arrival_time=now - 1)]
    s = _make_scheduler(reqs, {"a": 0, "b": 800})
    s._paw_local_refresh = 3
    s._paw_local_cache = {}
    s._promote_warmest(s.waiting)
    assert _calls(s) == 2
    assert [r.request_id for r in s.waiting] == ["b", "a"]
    s._promote_warmest(s.waiting)
    s._promote_warmest(s.waiting)
    assert _calls(s) == 2  # steps 2 and 3 reuse the cached local hit
    s._promote_warmest(s.waiting)
    assert _calls(s) == 4  # refreshed after 3 steps
    assert [r.request_id for r in s.waiting] == ["b", "a"]


def test_local_warmth_rescored_when_hashes_grow():
    now = time.time()
    reqs = [_make_request("a", arrival_time=now - 2), _make_request("b", arrival_time=now - 1)]
    s = _make_scheduler(reqs, {"a": 0, "b": 800})
    s._paw_local_refresh = 100
    s._paw_local_cache = {}
    s._promote_warmest(s.waiting)
    assert _calls(s) == 2
    reqs[0].block_hashes.append(object())
    s._promote_warmest(s.waiting)
    assert _calls(s) == 3  # only "a" changed


def test_local_cache_off_by_default():
    now = time.time()
    reqs = [_make_request("a", arrival_time=now - 2), _make_request("b", arrival_time=now - 1)]
    s = _make_scheduler(reqs, {"a": 0, "b": 800})
    for _ in range(3):
        s._promote_warmest(s.waiting)
    assert _calls(s) == 6


def test_gc_freeze_period():
    s = _make_scheduler([], {})
    with patch("gc.freeze") as freeze, patch("gc.collect") as collect:
        s._maybe_freeze_gc()  # off by default
        assert freeze.call_count == 0
        s._gc_freeze_s = 30.0
        s._gc_frozen_at = time.monotonic() - 31.0
        s._maybe_freeze_gc()
        assert freeze.call_count == 1 and collect.call_count == 1
        s._maybe_freeze_gc()
        assert freeze.call_count == 1
