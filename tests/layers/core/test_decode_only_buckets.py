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

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.layers.core import decode_only_buckets
from vllm_torchtpu.layers.core.sequence_layout import AllSequenceLayoutPlanner

PADDINGS = [16, 128, 1024, 4096]


@pytest.fixture(autouse=True)
def _reset_bound():
    yield
    decode_only_buckets.configure(None)


def test_off_by_default():
    assert decode_only_buckets.max_tokens() is None
    assert not decode_only_buckets.is_decode_only(16)
    assert decode_only_buckets.raise_past_decode_only(PADDINGS, 16, 7) == 16


def test_buckets_up_to_the_bound_are_decode_only():
    decode_only_buckets.configure(128)
    assert decode_only_buckets.is_decode_only(16)
    assert decode_only_buckets.is_decode_only(128)
    assert not decode_only_buckets.is_decode_only(1024)


@pytest.mark.parametrize(
    "padded, max_query_len, expected",
    [
        (16, 1, 16),  # pure decode keeps its bucket
        (128, 1, 128),
        (16, 2, 1024),  # a prefill token leaves the decode-only buckets
        (128, 100, 1024),
        (1024, 1024, 1024),  # already above the bound
    ],
)
def test_chunks_with_prefill_tokens_pad_past_the_bound(padded, max_query_len, expected):
    decode_only_buckets.configure(128)
    assert (
        decode_only_buckets.raise_past_decode_only(PADDINGS, padded, max_query_len)
        == expected
    )


def test_no_bucket_above_the_bound_is_an_error():
    decode_only_buckets.configure(128)
    with pytest.raises(ValueError, match="no token bucket above"):
        decode_only_buckets.raise_past_decode_only([16, 128], 16, 3)


def test_bound_must_be_positive():
    with pytest.raises(ValueError):
        decode_only_buckets.configure(0)


@pytest.mark.parametrize(
    "counts, expected",
    [
        ([1, 1, 1, 1], 16),
        ([1, 1, 1, 9], 1024),
        ([1024, 1], 4096),
    ],
)
def test_all_planner_reserves_decode_only_buckets(counts, expected):
    decode_only_buckets.configure(128)
    runner = SimpleNamespace(num_tokens_paddings=PADDINGS, _dp_target_bucket=None)
    planner = AllSequenceLayoutPlanner()
    counts_np = np.asarray(counts, dtype=np.int32)

    padded = planner.padded_num_tokens(
        runner=runner,
        scheduler_output=None,
        start_index=0,
        num_scheduled_tokens_per_req=counts_np,
    )
    plan = planner.prepare_real(
        runner=runner,
        scheduler_output=None,
        start_index=0,
        num_reqs=len(counts),
        num_scheduled_tokens_per_req=counts_np,
        total_num_scheduled_tokens=int(counts_np.sum()),
        use_max_model_len=True,
        target_num_reqs=8,
        padded_num_reqs=8,
    )

    assert padded == plan.local_padded_num_tokens == expected
