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
"""The RPA kernel fetches a schedule chunk's own entries into SMEM, in whole rows."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import kernel


@pytest.mark.parametrize(
    "element_size, num_steps, capacity, expected",
    [
        (8, 1, 8 * 256, 128),  # a one-step call reads one row, not 1024 entries
        (8, 9, 8 * 256, 128),
        (1, 9, 256, 128),  # per-step scalars (the total waits)
        (144, 9, 144 * 256, 1408),  # 1296 entries round up to the next 128
        (8, 16, 8 * 256, 128),
        (8, 17, 8 * 256, 256),
        (144, 256, 144 * 256, 144 * 256),  # a full chunk reads all of it
        (144, 300, 144 * 256, 144 * 256),  # never past the SMEM buffer
    ],
)
def test_schedule_read_size(element_size, num_steps, capacity, expected):
    size = kernel.schedule_read_size(element_size, num_steps, capacity)
    assert int(size) == expected
    size = kernel.schedule_read_size(element_size, jnp.int32(num_steps), capacity)
    assert int(size) == expected
