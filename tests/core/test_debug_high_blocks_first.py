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
"""debug_high_blocks_first: the free queue reversed, allocations take the
highest block ids first and the pool still frees and reuses normally."""

import types

from vllm.v1.core.block_pool import BlockPool

from vllm_torchtpu.core import prefix_aware_scheduler as pas


def test_high_blocks_first_allocates_from_the_top():
    pool = BlockPool(num_gpu_blocks=10, enable_caching=True, hash_block_size=16)
    sched = types.SimpleNamespace(kv_cache_manager=types.SimpleNamespace(block_pool=pool))
    pas._high_blocks_first(sched)
    assert pool.get_num_free_blocks() == 9  # block 0 is the null block
    got = pool.get_new_blocks(3)
    assert [b.block_id for b in got] == [9, 8, 7]
    pool.free_blocks(got)
    assert pool.get_num_free_blocks() == 9
    rest = pool.get_new_blocks(9)
    assert sorted(b.block_id for b in rest) == list(range(1, 10))


def test_knob_default_off():
    cfg = types.SimpleNamespace(additional_config={})
    assert pas._int_from_config(cfg, "debug_high_blocks_first", default=0, min_value=0) == 0
