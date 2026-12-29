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
"""`kernels/cost_estimate.py`: operand bytes and the rounded estimate a kernel
passes to XLA."""

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes


def test_nbytes_counts_each_operand_once_and_none_as_zero():
    a = jnp.zeros((4, 128), jnp.bfloat16)
    b = jax.ShapeDtypeStruct((3, 5), jnp.float32)
    c = jnp.zeros((7,), jnp.int8)

    assert nbytes(a) == 4 * 128 * 2
    assert nbytes(a, b, None, c) == 4 * 128 * 2 + 3 * 5 * 4 + 7
    assert nbytes() == 0


@pytest.mark.parametrize(
    "counts,want",
    [
        ({}, (0, 0, 0, 0)),
        (
            {"flops": 2.0 * 3 * 5, "bytes_accessed": 1024.4},
            (30, 0, 1024, 0),
        ),
        (
            {"transcendentals": 7.6, "remote_bytes": 3.5, "flops": 1e9},
            (1_000_000_000, 8, 0, 4),
        ),
    ],
)
def test_estimate_rounds_float_counts_into_a_pallas_cost_estimate(counts, want):
    est = estimate(**counts)

    got = (
        est.flops,
        est.transcendentals,
        est.bytes_accessed,
        est.remote_bytes_transferred,
    )
    assert got == want
    assert all(type(v) is int for v in got)
