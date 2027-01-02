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
"""Pure-Python math helpers shared by kernels and runtime modules."""

from __future__ import annotations


def largest_divisor(x: int, cap: int) -> int:
    """Largest divisor of `x` that is <= `cap`."""
    for candidate in range(min(x, cap), 0, -1):
        if x % candidate == 0:
            return candidate
    return 1


def next_power_of_2(x: int) -> int:
    """Smallest power of 2 that is >= `x` (`x` > 0)."""
    assert x > 0
    return 1 << (x - 1).bit_length()


def is_power_of_two(x: float) -> bool:
    """Whether `x` is 2**k for an integer k, negative k included (1/16 is)."""
    if not 0.0 < x < float("inf"):
        return False
    # A float's ratio in lowest terms has a power-of-two denominator.
    num, _ = float(x).as_integer_ratio()
    return num & (num - 1) == 0
