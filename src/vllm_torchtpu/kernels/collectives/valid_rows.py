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
"""Move only a step's valid rows in a remote-DMA collective.

A decode step pads its tokens to the compiled bucket (64 rows for 9 requests
of 4 tokens: 36 valid), and the padding costs the copies' bytes. A DMA's shape
is static, so the kernel branches on the row count: rows ``[0, R)`` with
``R`` the valid count rounded up to `RowSpec.granule`, one static case per
multiple of it. Every rank of the collective must pass the same count (it is
the step's token count).
"""

import dataclasses

import jax.numpy as jnp
from jax.experimental import pallas as pl

# Row rounding: a whole f32 sublane tile.
GRANULE = 8


@dataclasses.dataclass(frozen=True)
class RowSpec:
    """Which axis of each part's copied view holds the rows (None: copy the
    view whole), the bucket's row count, and the rounding of the valid
    count."""

    axes: tuple
    total: int
    granule: int = GRANULE

    def __post_init__(self):
        if self.total % self.granule:
            raise ValueError(f"{self.total} rows do not split into {self.granule}s")


def view(ref, axis, rows: int | None):
    """Rows [0, rows) of `ref` along `axis` (None: all of it)."""
    if axis is None or rows is None:
        return ref
    return ref.at[(slice(None),) * axis + (pl.ds(0, rows),)]


def for_valid_rows(spec: RowSpec | None, n_valid, body) -> None:
    """``body(rows)`` once: with no spec for every row (rows None), else under
    the static case whose row count covers `n_valid`, clamped to between one
    granule and every row."""
    if spec is None:
        body(None)
        return
    cases = spec.total // spec.granule
    blocks = jnp.clip((n_valid + spec.granule - 1) // spec.granule, 1, cases)
    for case in range(1, cases + 1):

        @pl.when(blocks == case)
        def _(rows=case * spec.granule):
            body(rows)
