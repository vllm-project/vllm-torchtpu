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
"""Cost estimates for TensorCore kernels.

Observed in xprof traces on a v6e: a `pallas_call` without a
`pl.CostEstimate` counted as free in XLA's cost analysis, XLA scheduled no
other work to overlap with it, and XProf's FLOPS utilization and roofline left
it out. An estimate counts the kernel's matmul FLOPs (two per multiply-add)
and its larger elementwise work, its exp, sigmoid, rsqrt and trigonometric
calls as transcendentals, and the bytes it moves between HBM and VMEM, each
operand counted once.
"""

from __future__ import annotations

import math

import jax
from jax.experimental import pallas as pl


def nbytes(*arrays: jax.Array | jax.ShapeDtypeStruct | None) -> int:
    """Bytes of the arrays' elements; None counts zero. Sub-byte types
    count their packed size (an int4 element is half a byte), rounded up to
    whole bytes."""
    return sum(
        (math.prod(a.shape) * jax.dtypes.itemsize_bits(a.dtype) + 7) // 8
        for a in arrays
        if a is not None
    )


def estimate(
    *,
    flops: float = 0,
    transcendentals: float = 0,
    bytes_accessed: float = 0,
    remote_bytes_transferred: float = 0,
) -> pl.CostEstimate:
    """A `pl.CostEstimate` of the rounded counts (they may come as floats)."""
    return pl.CostEstimate(
        flops=round(flops),
        transcendentals=round(transcendentals),
        bytes_accessed=round(bytes_accessed),
        remote_bytes_transferred=round(remote_bytes_transferred),
    )
