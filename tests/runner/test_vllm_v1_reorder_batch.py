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
"""reorder_batch_to_split_decodes_and_prefills puts decodes first."""

from types import SimpleNamespace

import numpy as np

from vllm_torchtpu.runner.vllm_v1.utils import (
    reorder_batch_to_split_decodes_and_prefills,
)


def _batch(num_computed, num_prompt):
    req_ids = [f"r{i}" for i in range(len(num_computed))]
    swaps = []

    def swap_states(a, b):
        swaps.append((a, b))
        req_ids[a], req_ids[b] = req_ids[b], req_ids[a]

    batch = SimpleNamespace(
        req_ids=req_ids,
        num_computed_tokens_cpu=np.array(num_computed),
        num_prompt_tokens=np.array(num_prompt),
        swap_states=swap_states,
    )
    return batch, swaps


def test_all_decodes_leave_the_batch_alone():
    batch, swaps = _batch([10, 20, 30], [5, 5, 5])
    scheduled = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(batch.req_ids, 1))
    assert not reorder_batch_to_split_decodes_and_prefills(batch, scheduled)
    assert swaps == []


def test_a_prefill_ahead_of_a_decode_moves_back():
    batch, swaps = _batch([0, 20], [8, 5])
    scheduled = SimpleNamespace(num_scheduled_tokens={"r0": 8, "r1": 1})
    assert reorder_batch_to_split_decodes_and_prefills(batch, scheduled)
    assert batch.req_ids == ["r1", "r0"]
    assert len(swaps) == 1


def test_a_one_token_chunk_still_prefilling_moves_behind_the_decodes():
    """One scheduled token is not enough to be a decode: a request that has
    not reached the end of its prompt goes behind the decodes."""
    batch, swaps = _batch([3, 20], [8, 5])
    scheduled = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(batch.req_ids, 1))
    assert reorder_batch_to_split_decodes_and_prefills(batch, scheduled)
    assert batch.req_ids == ["r1", "r0"]
    assert len(swaps) == 1
