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
"""Tests of which programs compact the DSA verify windows' KV."""

import pytest

from vllm_torchtpu.models.hy_v4_flash.ops.attention import program_compact_runs


@pytest.mark.parametrize(
    ("runs", "num_tokens", "min_tokens", "expected"),
    [
        (2, 16, 32, 0),
        (2, 31, 32, 0),
        (2, 32, 32, 2),
        (1, 1024, 32, 1),
        (0, 1024, 32, 0),
        (2, 16, 0, 2),
    ],
)
def test_programs_below_the_minimum_tokens_do_not_compact(
    runs, num_tokens, min_tokens, expected
):
    assert program_compact_runs(runs, num_tokens, min_tokens) == expected
