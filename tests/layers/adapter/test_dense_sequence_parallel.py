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
"""Tests for `dense_sequence_parallel` helpers that need no TPU."""

import pytest

from vllm_torchtpu.layers.adapter import dense_sequence_parallel

_FLAG = "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes"
_OFF = "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false"


@pytest.mark.parametrize(
    ("libtpu_args", "num_tokens", "hidden", "expected"),
    [
        ("", 2048, 12288, False),
        (f"{_FLAG}=67108864", 2048, 12288, False),
        (f"{_FLAG}=16777216", 2048, 12288, True),
        # The threshold is on the gathered output's bytes, inclusive.
        (f"--other=1 {_FLAG}=25165824", 2048, 12288, True),
        (f"{_FLAG}=25165825", 2048, 12288, False),
        (f"{_FLAG}=0", 2048, 12288, False),
        (f"{_FLAG}=16777216 {_OFF}", 2048, 12288, False),
        # Each half of a pair must stay lane-aligned.
        (f"{_FLAG}=16", 2048, 12288 + 128, False),
    ],
)
def test_gathers_fp8_as_pairs(
    monkeypatch: pytest.MonkeyPatch,
    libtpu_args: str,
    num_tokens: int,
    hidden: int,
    expected: bool,
) -> None:
    monkeypatch.setenv("LIBTPU_INIT_ARGS", libtpu_args)
    assert dense_sequence_parallel._gathers_fp8_as_pairs(num_tokens, hidden) is expected
