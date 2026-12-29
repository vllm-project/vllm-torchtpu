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
import torch

from vllm_torchtpu.host_buffer_pool import HostBufferPool


def _new(rows):
    return lambda: torch.empty(rows, 4)


def test_a_buffer_given_back_is_taken_again_for_its_key_only():
    pool = HostBufferPool(max_free=4)
    first = pool.take(8, _new(8))
    pool.give_back(8, first)
    assert pool.take(16, _new(16)) is not first
    assert pool.take(8, _new(8)) is first
    assert pool.free == 0


def test_the_pool_drops_the_buffer_free_the_longest_beyond_its_cap():
    pool = HostBufferPool(max_free=2)
    buffers = {rows: pool.take(rows, _new(rows)) for rows in (1, 2, 3)}
    for rows in (1, 2, 3):
        pool.give_back(rows, buffers[rows])
    assert pool.free == 2
    # The buffer of 1 row was free the longest and is gone.
    assert pool.take(1, _new(1)) is not buffers[1]
    assert pool.take(2, _new(2)) is buffers[2]
    assert pool.take(3, _new(3)) is buffers[3]


def test_a_key_keeps_each_of_its_free_buffers_through_takes_and_drops():
    pool = HostBufferPool(max_free=3)
    older, newer = pool.take(8, _new(8)), pool.take(8, _new(8))
    pool.give_back(8, older)
    pool.give_back(8, newer)
    # Taking one buffer of the key leaves the other for the next take.
    taken = [pool.take(8, _new(8)), pool.take(8, _new(8))]
    assert {id(buffer) for buffer in taken} == {id(older), id(newer)}
    pool.give_back(8, older)
    pool.give_back(8, newer)
    others = [pool.take(16, _new(16)), pool.take(16, _new(16))]
    for buffer in others:
        pool.give_back(16, buffer)
    # The cap drops the key's older buffer only; its newer one stays free.
    assert pool.free == 3
    assert pool.take(8, _new(8)) is newer
    assert pool.take(8, _new(8)) is not older


def test_a_pool_without_room_keeps_nothing_and_a_negative_cap_is_refused():
    pool = HostBufferPool(max_free=0)
    buffer = pool.take(8, _new(8))
    pool.give_back(8, buffer)
    assert pool.free == 0
    with pytest.raises(ValueError, match="at least 0"):
        HostBufferPool(max_free=-1)
