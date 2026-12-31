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
"""CPU tests for the PER_SEQ row-chunk bounds (`wrapper._row_part_bounds`)."""

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.gdn.v3 import wrapper


def _bounds(q_lens, num_rows, parts, chunk=128, slots=64):
    q_loc = np.concatenate([[0], np.cumsum(q_lens)])
    q_loc = np.concatenate([q_loc, np.full(slots - len(q_lens), q_loc[-1])])
    got = wrapper._row_part_bounds(
        jnp.asarray(q_loc, jnp.int32), num_rows, parts, chunk
    )
    return [int(b) for b in got]


def test_a_bound_inside_a_sequence_moves_to_its_next_tile():
    # 27 decode rows, then 862, 862, 4096 and 2048-row chunks: rows 2048 and
    # 4096 fall in the 4096-row sequence (starting at row 1751), 6144 in the last.
    bounds = _bounds([1] * 27 + [862, 862, 4096, 2048], 8192, 4)
    assert bounds == [0, 1751 + 384, 1751 + 2432, 5847 + 384, 8192]


def test_a_bound_on_a_sequence_edge_or_past_the_tokens_stays():
    assert _bounds([2048, 2048], 8192, 4) == [0, 2048, 4096, 6144, 8192]
    # The tile grid cannot pass the sequence's own end.
    assert _bounds([2000, 100], 4096, 2, chunk=128) == [0, 2100, 4096]


def test_bounds_end_each_equal_chunk_or_past_it():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q_lens = list(rng.integers(1, 3000, size=6))
        num_rows = 8192
        if sum(q_lens) > num_rows:
            continue
        bounds = _bounds(q_lens, num_rows, 4)
        for j, b in enumerate(bounds):
            assert j * num_rows // 4 <= b < j * num_rows // 4 + 128


def test_row_parts_keeps_one_call_where_decodes_may_pass_the_first_chunk():
    assert wrapper.row_parts(8192, 256, 4) == 4
    # More request slots than a chunk has rows: decodes may cross chunk 0.
    assert wrapper.row_parts(8192, 3000, 4) == 1
    # Decode-shaped programs run PER_SEQ inside the ring kernel.
    assert wrapper.row_parts(256, 256, 2) == 1
    assert wrapper.row_parts(5120, 256, 3) == 1
    assert wrapper.row_parts(8192, 256, 1) == 1
