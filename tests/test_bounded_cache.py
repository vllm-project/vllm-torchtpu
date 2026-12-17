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
import pytest

from vllm_torchtpu.bounded_cache import BoundedCache


def test_a_full_cache_evicts_its_oldest_entry_to_admit_a_new_one():
    cache = BoundedCache(3)
    for k in "abc":
        cache.put(k, k.upper())
    assert cache.get("a") == "A"  # a lookup does not refresh "a"
    cache.put("d", "D")
    assert list(cache) == ["b", "c", "d"]
    assert "a" not in cache and cache.get("a") is None
    assert len(cache) == 3 and cache.get("d") == "D"


def test_replacing_a_value_keeps_every_entry():
    cache = BoundedCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 3)
    assert list(cache) == ["a", "b"] and cache.get("a") == 3


def test_clear_and_capacity():
    cache = BoundedCache(1)
    cache.put("a", 1)
    cache.clear()
    assert len(cache) == 0 and cache.capacity == 1
    with pytest.raises(ValueError, match="at least 1"):
        BoundedCache(0)
