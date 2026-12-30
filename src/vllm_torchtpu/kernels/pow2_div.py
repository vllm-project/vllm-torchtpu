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
"""Floor division and modulo by a constant as shifts and masks.

`x // d` and `x % d` on int32 values reach Mosaic as a signed division plus
a floor correction (`jnp.floor_divide`, `jnp.remainder`), also when `d` is a
power of two. On a v6e, a kernel loop of dependent scalar divisions by 4
took 12.1 ns per iteration with `//` and 9.2 ns with `floor_div`. That adds
up in a kernel that walks requests or KV blocks one at a time. In two's
complement an arithmetic right shift by `k` is floor division by `2**k` and a
mask with `2**k - 1` is the floor modulo, for every sign, so these give the
same values as `//` and `%`.
"""

from __future__ import annotations

import jax


def _shift(d: int) -> int | None:
    """log2 of `d` when it is a power of two, else None."""
    if d <= 0:
        raise ValueError(f"divisor must be positive, got {d}")
    return d.bit_length() - 1 if d & (d - 1) == 0 else None


def floor_div(x: jax.Array, d: int) -> jax.Array:
    """`x // d` for integer `x` and a static `d > 0`."""
    k = _shift(d)
    return x // d if k is None else x >> k


def floor_mod(x: jax.Array, d: int) -> jax.Array:
    """`x % d` for integer `x` and a static `d > 0`."""
    k = _shift(d)
    return x % d if k is None else x & (d - 1)
